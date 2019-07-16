// Flow through hexagonal packed spheres
// assuming permeable (penalty method) and 
// immpermeable (immersed boundary method)
// solid particles.
#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "FDM/Ferrite.h"
#include "FDM/Flannel.h"
#include "init/HexCylinders.h"
#include "IO/CollectiveSingleFile.h"
#include "IO/XDMFWriter.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

namespace pt = boost::property_tree;
typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;
typedef Yarn::StridedScalarFieldType StridedScalarFieldType;

const int NX=43, NY=25, NZ=1;
size_t NP=NX*NY*NZ;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

double simtime=0.0;
double timestepsize=0.0;
double last_checkpoint_simtime=0.0;

// Calculate total flux through the right periodic boundary
static double calc_utotal(StridedScalarFieldType FU, StridedScalarFieldType U) {
  int xrank=cartcomm.x.rank();
  int xsize=cartcomm.x.size();
  double dely = param.getfloat("dely");
  double utotal=0.0;
  Kokkos::parallel_reduce(NY*NZ, KOKKOS_LAMBDA(const size_t n, double& lsum) {
    int i,j,k;
    TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
    int nr = Inego<NX,NY,NZ>(NX-1,j,k);
    if(xrank==xsize-1 && FU(nr)>0.0) lsum+=std::fmin(FU(nr),dely)*U(nr);
  }, Kokkos::Sum<double>(utotal));
  utotal=boost::mpi::all_reduce(globalcomm, utotal, std::plus<double>());
  return utotal;
}

/* ---------------------------------------------------------------------- */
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
  param=RunParams(globalcomm, inputfile);
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  double delx=param.getfloat("delx");
  double dely=param.getfloat("dely");
  double delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), 0.0, delx, dely, delz);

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

  // Initialize hexagonal packing
  ScalarFieldType F("F",  NP);
  const double pi = 4.0*atan(1.0);
  double rr = 1.0;
  if(param.present("radius_ratio")) rr= param.getfloat("radius_ratio") ;
  double cc = 0.0;
  if(param.present("solid_fraction")) cc = param.getfloat("solid_fraction");
  double r2 = sqrt(NX*px*delx*NY*py*dely*cc/pi/(1.+rr*rr));
  double r1 = r2*rr ;
  double rav = 0.5*(r1+r2);
  initHexCylinders(NP,NX,NY,NZ,F,r1,r2);
  CollectiveWriteScalartoSingleFile("./data/F.dat", NX, NY, NZ,    F);

  const double dt = param.getfloat("timestepsize");
  timestepsize=param.getfloat("timestepsize");

  // Get level set on U momentum nodes, used for
  // calculating average velocity
  ScalarFieldType FU("FU",  NP);
  Staggered<NX,NY,NZ>::P2U(F,FU);

  const double FP = param.getfloat("dPdx");
  const double mu = param.getfloat("mu_P");
  const double rho= param.getfloat("rho_P");
  double Ly = ((double) NY*py)*dely - 2.0*r1;
  double Re_ibm, Re_bpm;

  /* ---------------------------------------------------------------------- */
  /*                      Using permeable particles                         */
  /* ---------------------------------------------------------------------- */
  {
    VectorFieldType Vel ("Vel" , NP, 3);
    Yarn::StridedScalarFieldType U = Kokkos::subview(Vel, Kokkos::ALL(), 0);
    Yarn::StridedScalarFieldType V = Kokkos::subview(Vel, Kokkos::ALL(), 1);
    Yarn::StridedScalarFieldType W = Kokkos::subview(Vel, Kokkos::ALL(), 2);
    ScalarFieldType P("P",  NP);
    param.set("two_scale_porosity", "true");
    param.set("small_permeability", "1e-4");
    double utotal=0.0;
    double Re, Re0=999.9;
    int current_timestep=0;
    Flannel<NX,NY,NZ>::calcCorrector(F,U,V,W,P);
    FlowFence<NX,NY,NZ>::apply_bc(U,V,W,P);
    for (int timestepcount=1+current_timestep; timestepcount<=param.getint("numtimesteps"); timestepcount++) {
      // Begin time loop
      /* ---------------------------------------------------------------------- */
      {
        Flannel<NX,NY,NZ>::calcPredictor(F,Vel);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P,"velocity");
        Flannel<NX,NY,NZ>::solvePPE(F,Vel,P);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P,"pressure");
        Flannel<NX,NY,NZ>::calcCorrector(F,Vel,P);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P);
      }
      simtime+=timestepsize;
      double uavg=calc_utotal(FU,U)/Ly;
      Re = rho*uavg*2.0*rav/mu;
      // -------------------------
      if(std::fabs((Re0-Re)/FP/dt)<1.0) {
        if(globalcomm.rank()==0) 
          printf("BPM: Num iters = %d, Reynolds number = % 6e\n", timestepcount, Re  );
        break;
      }
      Re0=Re;
    } // End time loop
    /* ---------------------------------------------------------------------- */
    // Get velocity vectors at pressure nodes
    Yarn::VectorFieldType S("S", NP, 3);
    Staggered<NX,NY,NZ>::get_velocity(U,V,W,S);
    //---------------------------

    CollectiveWriteVectortoSingleFile("./data/SBPM.dat", NX, NY, NZ, 3, S);
    CollectiveWriteScalartoSingleFile("./data/PBPM.dat", NX, NY, NZ,    P);

    if(globalcomm.rank()==0) {
      XDMFWriter xdmfwriter("BPM", 
                             NX*px    , NY*py    , NZ*pz    ,
                             grid.x(0), grid.y(0), grid.z(0),
                             delx     , dely     , delz      );
      xdmfwriter.add_scalar("F", "F.dat");
      xdmfwriter.add_scalar("P", "PBPM.dat");
      xdmfwriter.add_vector("V", "SBPM.dat");
      xdmfwriter.write_xdmf_file("./data/BPM.xdmf");
    }
    Re_bpm = Re;
  } 
  /* ---------------------------------------------------------------------- */
  /*                    Using impermeable particles                         */
  /* ---------------------------------------------------------------------- */
  {
    VectorFieldType Vel ("Vel" , NP, 3);
    Yarn::StridedScalarFieldType U = Kokkos::subview(Vel, Kokkos::ALL(), 0);
    Yarn::StridedScalarFieldType V = Kokkos::subview(Vel, Kokkos::ALL(), 1);
    Yarn::StridedScalarFieldType W = Kokkos::subview(Vel, Kokkos::ALL(), 2);
    ScalarFieldType P("P",  NP);
    param.set("two_scale_porosity", "false");
    param.set("immersed_bc_type", "no_slip");
    double utotal=0.0;
    double Re, Re0=999.9;
    int current_timestep=0;
    Ferrite<NX,NY,NZ>::calcCorrector(F,U,V,W,P);
    FlowFence<NX,NY,NZ>::apply_bc(U,V,W,P);
    for (int timestepcount=1+current_timestep; timestepcount<=param.getint("numtimesteps"); timestepcount++) {
      // Begin time loop
      /* ---------------------------------------------------------------------- */
      {
        Ferrite<NX,NY,NZ>::calcPredictor(F,Vel);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P,"velocity");
        Ferrite<NX,NY,NZ>::solvePPE(F,Vel,P);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P,"pressure");
        Ferrite<NX,NY,NZ>::calcCorrector(F,Vel,P);
        FlowFence<NX,NY,NZ>::apply_bc(Vel,P);
      }
      simtime+=timestepsize;
      double uavg=calc_utotal(FU,U)/Ly;
      Re = rho*uavg*2.0*rav/mu;
      // -------------------------
      if(std::fabs((Re0-Re)/FP/dt)<1.0) {
        if(globalcomm.rank()==0) 
          printf("IBM: Num iters = %d, Reynolds number = % 6e\n", timestepcount, Re  );
        break;
      }
      Re0=Re;
    } // End time loop
    /* ---------------------------------------------------------------------- */
    // Get velocity vectors at pressure nodes
    Yarn::VectorFieldType S("S", NP, 3);
    Staggered<NX,NY,NZ>::get_velocity(Vel,S);
    // Clean ghost region for plotting
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      for (int p=0; p<3; p++) 
        S(n,p) = F(n)<0.0 ? 0.0 : S(n,p);
    } );
    //---------------------------

    CollectiveWriteVectortoSingleFile("./data/SIBM.dat", NX, NY, NZ, 3, S);
    CollectiveWriteScalartoSingleFile("./data/PIBM.dat", NX, NY, NZ,    P);

    if(globalcomm.rank()==0) {
      XDMFWriter xdmfwriter("IBM", 
                             NX*px    , NY*py    , NZ*pz    ,
                             grid.x(0), grid.y(0), grid.z(0),
                             delx     , dely     , delz      );
      xdmfwriter.add_scalar("F", "F.dat");
      xdmfwriter.add_scalar("P", "PIBM.dat");
      xdmfwriter.add_vector("V", "SIBM.dat");
      xdmfwriter.write_xdmf_file("./data/IBM.xdmf");
    }
    Re_ibm = Re;
  } 
  if(std::fabs(Re_ibm-Re_bpm)/Re_ibm>0.25) return 1;
  return 0;
}
