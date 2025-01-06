// Oscillating drop test using second order level set method.
// TODO: Use RK44 for time integration.
// For unit test, fluid viscosity is made very high. So
// the system reaches equilibrium within a few time steps.
// Area, circularity and kinetic energy are used as 
// correctness measures.
#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "FDM/Denim.h"
#include "RunParams.h"
#include "Utils.h"
#include "IO/CollectiveSingleFile.h"
#include "FDM/Haegher.h"
#include "FDM/Flannel.h"
#include "init/Ellipse.h"
#include "IO/Writer.h"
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

const int NX=32, NY=32, NZ=1;
size_t NP=NX*NY*NZ;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

double simtime=0.0;
double timestepsize=0.0;
double last_checkpoint_simtime=0.0;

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
  grid=Greige(0.5*delx, 0.5*delx, 0.0, delx, dely, delz);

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

  int current_timestep=0;
  int xrank = cartcomm.x.rank();
  int xsize = cartcomm.x.size();
  int yrank = cartcomm.y.rank();
  int ysize = cartcomm.y.size();
  double ke ; // Kinetic energy
  Kokkos::View<double**> UVW ("StaggeredVelocity", NP, 3);
  Yarn::StridedScalarFieldType U = Kokkos::subview(UVW, Kokkos::ALL(), 0) ;
  Yarn::StridedScalarFieldType V = Kokkos::subview(UVW, Kokkos::ALL(), 1) ;
  Yarn::StridedScalarFieldType W = Kokkos::subview(UVW, Kokkos::ALL(), 2) ;
  ScalarFieldType P("P",  NP);
  ScalarFieldType F("F",  NP);
  ScalarFieldType D("D",  NP);
  ScalarFieldType R("R",  NP);
  ScalarFieldType D2("D2",  NP);
  const double pi = 4.0*atan(1.0);
  double lc[3] = { 10.0,10.0,0.0};
  double major_ax = param.getfloat("major_ax");
  double minor_ax = param.getfloat("minor_ax");
  initEllipse(NP,NX,NY,NZ,F,lc,major_ax, minor_ax);
  Writer<NX,NY,NZ>::WriteScalarToFile(F ,"F" );
  Ikat<NX,NY,NZ>::initialize   <ENO2M   , ENO2P   >(F, 0.0, D, true);
  Ikat<NX,NY,NZ>::solve_eikonal<Upwind1M, Upwind1P>(F, 0.0, D      );
  Ikat<NX,NY,NZ>::solve_eikonal<Upwind2M, Upwind2P>(F, 0.0, D      );
  Writer<NX,NY,NZ>::WriteScalarToFile(D ,0,"D" );
  //Flannel<NX,NY,NZ>::calcCorrector(D,U,V,W,P);
  Flannel<NX,NY,NZ>::calcCorrector(D,UVW,P);
  FlowFence<NX,NY,NZ>::apply_bc(UVW,P);
  // Initialize velocities
  if(param.present("rst") && param.getbool("rst")) {
     int restart_timestep=param.getint("restart_timestep");
     std::string restart_dir=param.getstring("restart_dir");
     char timeext[20];
     sprintf(timeext,"%06d", restart_timestep);
     std::string timestamp = std::string(timeext);
     std::string U_file=restart_dir+"/U"+timestamp+".dat";
     std::string V_file=restart_dir+"/V"+timestamp+".dat";
     std::string W_file=restart_dir+"/W"+timestamp+".dat";
     std::string P_file=restart_dir+"/P"+timestamp+".dat";
     std::string D_file=restart_dir+"/D"+timestamp+".dat";
     CollectiveReadScalarfromSingleFile(U_file, NX, NY, NZ, U);
     CollectiveReadScalarfromSingleFile(V_file, NX, NY, NZ, V);
     CollectiveReadScalarfromSingleFile(W_file, NX, NY, NZ, W);
     CollectiveReadScalarfromSingleFile(P_file, NX, NY, NZ, P);
     CollectiveReadScalarfromSingleFile(D_file, NX, NY, NZ, D);
     current_timestep=restart_timestep;
  }
  // Get velocity vectors at pressure nodes
  Yarn::VectorFieldType S("S", NP, 3);
  Staggered<NX,NY,NZ>::get_velocity(UVW,S);
  Writer<NX,NY,NZ>::WriteVectorToFile(S  , 3, 0, "S");
  Writer<NX,NY,NZ>::WriteVectorToFile(UVW, 3, 0, "StaggeredVel");
  Writer<NX,NY,NZ>::WriteScalarToFile(P, 0, "P");
  timestepsize=param.getfloat("timestepsize");
  for (int timestepcount=1+current_timestep; timestepcount<=param.getint("numtimesteps"); timestepcount++) {// Begin time loop
    /* ---------------------------------------------------------------------- */
    // Other exit conditions to break out of the time loop
    if ( param.present("maxsimtime") && simtime > param.getfloat("maxsimtime") ) break ;
    {
      ScalarFieldType D0("D0", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        D0(n)=D(n);
      } );
      // Advect level set function and reinitialize
      Haegher<NX,NY,NZ,HOUC3M,HOUC3P>::Advect(D,S,D2);
      Ikat<NX,NY,NZ>::initialize   <ENO2M   , ENO2P   >(D2, 0.0, D, true);
      Ikat<NX,NY,NZ>::solve_eikonal<Upwind1M, Upwind1P>(D2, 0.0, D);
      Ikat<NX,NY,NZ>::solve_eikonal<Upwind2M, Upwind2P>(D2, 0.0, D, 10.0*delx);
      //---------------------------
      // Solve for flow field and pressure
      //Flannel<NX,NY,NZ>::calcPredictor(D0,D,U,V,W);
      Flannel<NX,NY,NZ>::calcPredictor(D0,D,UVW);
      FlowFence<NX,NY,NZ>::apply_bc(UVW,P,"velocity");
      //Flannel<NX,NY,NZ>::solvePPE(D,U,V,W,P);
      Flannel<NX,NY,NZ>::solvePPE(D,UVW,P);
      FlowFence<NX,NY,NZ>::apply_bc(UVW,P,"pressure");
      //Flannel<NX,NY,NZ>::calcCorrector(D,U,V,W,P);
      Flannel<NX,NY,NZ>::calcCorrector(D,UVW,P);
      FlowFence<NX,NY,NZ>::apply_bc(UVW,P);
      //---------------------------
      Staggered<NX,NY,NZ>::get_velocity(UVW,S);
      // Calculate kinetic energy
      double rho_N = param.present("rho_N") ? param.getfloat("rho_N") : 1.0;
      double rho_P = param.present("rho_P") ? param.getfloat("rho_P") : 1.0;
      Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lsum) {
        if(D(n)<0.0) {
          double Sm=0.0;
          for (int p=0; p<3; p++) Sm+= S(n,p)*S(n,p);
          const double rhon = rho_N + (rho_P-rho_N)*He(D(n), delx);
          lsum+=0.5*rhon*Sm;
        }
      }, Kokkos::Sum<double>(ke) );
      ke = boost::mpi::all_reduce(globalcomm, ke, std::plus<double>());
    }
    simtime+=timestepsize;
	
   /* ---------------------------------------------------------------------- */
   //checkpoint under these conditions
   if( ( param.present("checkpointfrequency") && timestepcount%param.getint("checkpointfrequency")==0 )  ||
       ( param.present("checkpointinterval") && simtime>last_checkpoint_simtime+param.getfloat("checkpointinterval") )       ) {
      Writer<NX,NY,NZ>::WriteValueToFile(simtime, ke, "KE");
      Writer<NX,NY,NZ>::WriteScalarToFile(P, timestepcount, "P");
      Writer<NX,NY,NZ>::WriteScalarToFile(D, timestepcount, "D");
      Writer<NX,NY,NZ>::WriteVectorToFile(UVW, 3, timestepcount, "StaggeredVel");
      Writer<NX,NY,NZ>::WriteVectorToFile(S  , 3, timestepcount, "S");
      char timeext[20];
      sprintf(timeext, "%06d", timestepcount);
      std::string timestamp = std::string(timeext);
      XDMFWriter xdmfwriter("OscillatingDrop", 
                             NX*px    , NY*py    , NZ*pz    ,
                             grid.x(0), grid.y(0), grid.z(0),
                             delx     , dely     , delz      );
      xdmfwriter.add_scalar("D", "D"+timestamp+".dat");
      xdmfwriter.add_scalar("P", "P"+timestamp+".dat");
      xdmfwriter.add_vector("V", "S"+timestamp+".dat");
      xdmfwriter.write_xdmf_file("./data/OscillatingDrop"+timestamp+".xdmf");
   };
   /* ---------------------------------------------------------------------- */
  } // End time loop
  /* ---------------------------------------------------------------------- */
  if(globalcomm.rank()==0) printf("At t= %.2f, KE = %8.4f \n", simtime, ke);
  if (std::fabs(ke-0.347) > 0.001) return 1;
  return 0;
}
