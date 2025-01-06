#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "FDM/Denim.h"
#include "FDM/Ikat.h"
#include "RunParams.h"
#include "Utils.h"
#include "IO/CollectiveSingleFile.h"
#include "init/OneCylinder.h"
#include "FDM/Scorzalite.h"
#include "IBM/Draugr.h"
#include "IBM/Ondine.h"
#include "FDM/Fence.h"
#include "IO/XDMFWriter.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

namespace pt = boost::property_tree;
typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=16, NY=16, NZ=1;
size_t NP=NX*NY*NZ;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

// --------------------------------------------------------------------------
// Analytical solutions
// --------------------------------------------------------------------------
// Stream Function
void analyticalStreamFcn(const int NX, 
                         const int NY, 
                         const int NZ, 
                         ScalarFieldType S, 
                         double Uinf /* Far field velocity */, 
                         double a /* Radius of cylinder */ ) {

  double *Fa=new double[NX*NY*NZ];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        Fq(i,j,k) = Uinf*r*sin(theta)*(1.-a*a/r/r);
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, S);
  delete[] Fa;
}

// Potential Function
void analyticalPotentialFcn(const int NX, 
                            const int NY, 
                            const int NZ,
                            ScalarFieldType P, 
                            double Uinf /* Far field velocity */,
                            double a /* Radius of cylinder */ ) {

  double *Fa=new double[NX*NY*NZ];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        Fq(i,j,k) = Uinf*r*cos(theta)*(1.+a*a/r/r);
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, P);
  delete[] Fa;
}
// --------------------------------------------------------------------------

static void solvePoisson( ScalarFieldType F   ,
                          ScalarFieldType P   , 
                          std::string immersed_bc_type = "none") {

  const double delx = param.getfloat("delx");
  const double dely = param.getfloat("dely");
  const double delz = param.getfloat("delz");

  // Iterative solve for pressure
  const int maxiter=500000;
  int niter=0, nupdt=0;
  double tol = 1e-3*delx*delx*delx ;
  do {
    niter++;

    // Apply boundary condition on the immersed surface
    if (immersed_bc_type != "none") {
      double val = param.present ("immersed_bc_val") ? 
                   param.getfloat("immersed_bc_val") : 0.0 ;
      if (immersed_bc_type == "dirichlet") 
        Draugr<NX,NY,NZ>::apply_ibc(P,F,val);
      else if (immersed_bc_type == "neumann")
        Ondine<NX,NY,NZ>::apply_ibc(P,F,val);
      else 
        exit(EXIT_FAILURE);
    }

    // Store current pressure values
    ScalarFieldType Po("Po", NP);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { Po(n)=P(n); } );

    // Solve PPE at each iteration
    Scorzalite<NX,NY,NZ>::advance(P);
    Fence<NX,NY,NZ>::apply_bc(P);

    // Error check and update
    Kokkos::parallel_reduce(NX*NY*NZ, KOKKOS_LAMBDA(const size_t n, int& update) {
      if(F(n)>0.0 && std::fabs(P(n)-Po(n))>tol) update++;
    }, Kokkos::Sum<int>(nupdt));
    nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<int>());

  } while(nupdt>0 && niter<maxiter);
  if(globalcomm.rank()==0) printf("PPE took %6d iterations\n", niter);
}

double simtime=0.0;
double timestepsize=0.0;
double last_checkpoint_simtime=0.0;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;

  int opt; std::string bovinitfile, inputfile;
  while ((opt = getopt(argc, argv, "i:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i inputfile] [-b bovinitfile] \n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }

  // --------------------------------------------------------------------------
  // Set params
  // --------------------------------------------------------------------------
  // BC in x and y dir will be set later
  // specific to stream and potential functions.
  param.set("periodic_x","false");
  param.set("periodic_y","false");
  param.set("periodic_z","true" );
  param.set("radius", "0.235893");
  param.set("Uinf", "1.0");
  // Cylinder centered at (0,0,0)
  double lc[3] = {0.0, 0.0, 0.0};
  param.set("px","2");
  param.set("py","2");
  param.set("pz","1");
  // Computational domain is unit square
  const double h = 1./NX/param.getint("px");
  param.set("delx", std::to_string(h));
  param.set("dely", std::to_string(h));
  param.set("delz", std::to_string(h));
  // --------------------------------------------------------------------------

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  double delx=param.getfloat("delx");
  double dely=param.getfloat("dely");
  double delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), 0.0, delx, dely, delz);

  if(globalcomm.rank()==0) param.print();
  if(globalcomm.rank()==0){
    double dx=delx;
    double dy=dely;
    double dz=delz;
    std::cout << "Run started on " << Utils::now("%c") << std::endl;
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "MPI toplogy is       ("               << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
    std::cout << "Grid spacing in um   ("               << dx << "," << dy << "," << dz << ") \n";
  };

  // --------------------------------------------------------------------------
  // Initialization
  // --------------------------------------------------------------------------
  ScalarFieldType F("F",  NP);
  initOneCylinder(NP,NX,NY,NZ,F,lc,param.getfloat("radius"));
  // --------------------------------------------------------------------------

  // --------------------------------------------------------------------------
  // Solution
  // --------------------------------------------------------------------------
  ScalarFieldType PS("PS",  NP); // Stream function
  {
    if(globalcomm.rank()==0) printf("Solving for stream function\n");
    param.set("bc_x_lft","StreamFunction");
    param.set("bc_x_rgt","StreamFunction");
    param.set("bc_y_lft","StreamFunction");
    param.set("bc_y_rgt","StreamFunction");
    //Scorzalite<NX,NY,NZ>::solvePoisson(F,PS,"dirichlet");
    solvePoisson(F,PS,"dirichlet");
  }

  ScalarFieldType PP("PP",  NP); // Potential function
  {
    if(globalcomm.rank()==0) printf("Solving for potential function\n");
    param.set("bc_x_lft","PotentialFunction");
    param.set("bc_x_rgt","PotentialFunction");
    param.set("bc_y_lft","PotentialFunction");
    param.set("bc_y_rgt","PotentialFunction");
    //Scorzalite<NX,NY,NZ>::solvePoisson(F,PP,"neumann"  );
    solvePoisson(F,PP,"neumann"  );
  }
  // --------------------------------------------------------------------------

  // --------------------------------------------------------------------------
  // Output
  // --------------------------------------------------------------------------
  CollectiveWriteScalartoSingleFile("./data/F.dat"                , NX, NY, NZ, F );
  CollectiveWriteScalartoSingleFile("./data/StreamFunction.dat"   , NX, NY, NZ, PS);
  CollectiveWriteScalartoSingleFile("./data/PotentialFunction.dat", NX, NY, NZ, PP);
  if(globalcomm.rank()==0) {
    XDMFWriter xdmfwriter("PotentialFlow", 
                           NX*px    , NY*py    , NZ*pz    ,
                           grid.x(0), grid.y(0), grid.z(0),
                           delx     , dely     , delz      );
    xdmfwriter.add_scalar("F" , "F.dat");
    xdmfwriter.add_scalar("PS", "StreamFunction.dat");
    xdmfwriter.add_scalar("PP", "PotentialFunction.dat");
    xdmfwriter.write_xdmf_file("./data/PotentialFlow.xdmf");
  }
  // --------------------------------------------------------------------------

  // --------------------------------------------------------------------------
  // Error check
  // --------------------------------------------------------------------------
  const double Uinf = param.getfloat("Uinf");
  const double a    = param.getfloat("radius");
  const int    xrank= cartcomm.x.rank();
  const int    yrank= cartcomm.y.rank();
  {
    ScalarFieldType PA("PA", NP); // Analytical solution
    analyticalStreamFcn(NX,NY,NZ,PA,Uinf,a);
    double Lerr = 0.0; // L2 error
    double Linf = 0.0; // Linf error
    double ncnt = 0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lsum) {
      if(F(n)>0.0) lsum+= (PS(n)-PA(n))*(PS(n)-PA(n));
    }, Kokkos::Sum<double>(Lerr) );
    boost::mpi::all_reduce(globalcomm, Lerr, std::plus<double>());
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lsum) {
      if(F(n)>0.0) lsum+= 1.0;
    }, Kokkos::Sum<double>(ncnt) );
    boost::mpi::all_reduce(globalcomm, ncnt, std::plus<double>());
    Lerr = sqrt(Lerr/ncnt);
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
      if(F(n)>0.0) lmax= std::fmax(std::fabs(PS(n)-PA(n)), lmax);
    }, Kokkos::Max<double>(Linf) );
    boost::mpi::all_reduce(globalcomm, Linf, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) 
      printf("Error in stream function <L2, Linf> = <% 6e, % 6e>\n", Lerr, Linf);
    if(Lerr>1e-3) return 1;
  }
  {
    ScalarFieldType PA("PA", NP); // Analytical solution
    analyticalPotentialFcn(NX,NY,NZ,PA,Uinf,a);
    double Lerr = 0.0; // L2 error
    double Linf = 0.0; // Linf error
    double ncnt = 0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lsum) {
      if(F(n)>0.0) lsum+= (PP(n)-PA(n))*(PP(n)-PA(n));
    }, Kokkos::Sum<double>(Lerr) );
    boost::mpi::all_reduce(globalcomm, Lerr, std::plus<double>());
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lsum) {
      if(F(n)>0.0) lsum+= 1.0;
    }, Kokkos::Sum<double>(ncnt) );
    boost::mpi::all_reduce(globalcomm, ncnt, std::plus<double>());
    Lerr = sqrt(Lerr/ncnt);
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
      if(F(n)>0.0) lmax= std::fmax(std::fabs(PP(n)-PA(n)), lmax);
    }, Kokkos::Max<double>(Linf) );
    boost::mpi::all_reduce(globalcomm, Linf, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) 
      printf("Error in potential function <L2, Linf> = <% 6e, % 6e>\n", Lerr, Linf);
    if(Lerr>1e-3) return 1;
  }
  // --------------------------------------------------------------------------
    
  return 0;
}
