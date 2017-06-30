#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "IO/CollectiveSingleFile.h"
// #include "init/initF.h"
#include "init/ShearFieldTest.h"
#include "analysis/Hedron.h"
#include "Aztec.h"

typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=64, NY=64, NZ=1;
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

  int opt; std::string mechanismfile, inputfile;
  while ((opt = getopt(argc, argv, "i:m:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    case 'm':
      mechanismfile=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i inputfile] [-m mechanismfile] \n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }
  param=RunParams(globalcomm, inputfile);
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

   float delx=param.getfloat("delx");
   float dely=param.getfloat("dely");
   float delz=param.getfloat("delz");
   grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), -0.5*delz*(NZ*pz-1), delx, dely, delz);

  if(globalcomm.rank()==0){
   float dx=param.getfloat("delx")*1e6;
   float dy=param.getfloat("dely")*1e6;
   float dz=param.getfloat("delz")*1e6;
   float sx=(NX-1)*dx/1e3;
   float sy=(NY-1)*dy/1e3;
   float sz=(NZ-1)*dz/1e3;
   if(param.getbool("periodic_x")) sx=NX*dx/1e3;
   if(param.getbool("periodic_y")) sy=NY*dy/1e3;
   if(param.getbool("periodic_z")) sz=NZ*dz/1e3;
    std::cout << "Run started on " << Utils::now("%c") << std::endl;
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
    std::cout << "Grid spacing in um   ("               << dx << "," << dy << "," << dz << ") \n";
    std::cout << "Domain size  in mm   ("               << sx << "," << sy << "," << sz << ") \n";
  };

  Kokkos::initialize();
  if(globalcomm.rank()==0) Kokkos::DefaultExecutionSpace::print_configuration(std::cout);

  /* ---------------------------------------------------------------------- */

// -------------- Begin initialization ---------------------------------------
  Hedron<NX,NY,NZ+1> isosurface;
  // initF initialize;
  ScalarFieldType D("D", NP);
  ScalarFieldType D_for_VOF("D_for_VOF", NX*NY*(NZ+1));
  VectorFieldType V("V", NP, 3);
  ScalarFieldType VOF("VOF", NX*NY*(NZ+1));
  double Vo;
  {
  ScalarFieldType F("F", NP);
  // initialize.ShearFieldTest(NX,NY,NZ,F);
  // initialize.ShearFieldTestVelocity(NX,NY,NZ,V,simtime);
  ShearFieldTest(NX,NY,NZ,F);
  ShearFieldTestVelocity(NX,NY,NZ,V,simtime);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D);
  // Reinit<NX,NY,NZ>::redistance(F,D);
  Kokkos::parallel_for(NX*NY*NZ,KOKKOS_LAMBDA(const size_t& n) { D(n)=F(n); } );
// Find total volume --------------------------------------------------------

  Gossamer<double,NX,NY,NZ,0,0,0,0,0,1>::fill_ghost(D,D_for_VOF);
  VOF=isosurface.compute_volume(D_for_VOF,0.0);
  double V_tot;
  Kokkos::parallel_reduce(NX*NY*(NZ+1), KOKKOS_LAMBDA(const size_t& n, double& V_) {
    V_+=VOF(n);
  }, V_tot);
  V_tot=boost::mpi::all_reduce(globalcomm, V_tot, std::plus<double>());
  Vo=V_tot;

  char timeext[20];
  sprintf(timeext,"%.5E", simtime);
  CollectiveWriteScalartoSingleFile("./data/SingleVortexF-"+std::string(timeext)+".dat", NX, NY, NZ, F);
  if(globalcomm.rank()==0) {
  FILE * bovfile = fopen(std::string("./data/SingleVortexF-"+std::string(timeext)+".bov").c_str(), "w");
  fprintf(bovfile, "DATA_FILE: SingleVortexF-%s.dat\n",timeext);
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: F\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }
  CollectiveWriteScalartoSingleFile("./data/SingleVortexD-"+std::string(timeext)+".dat", NX, NY, NZ, D);
  if(globalcomm.rank()==0) {
  FILE * bovfile = fopen(std::string("./data/SingleVortexD-"+std::string(timeext)+".bov").c_str(), "w");
  fprintf(bovfile, "DATA_FILE: SingleVortexD-%s.dat\n",timeext);
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: D\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }
  }
// ---------------- End initialization -----------------------------------------

  /* ---------------------------------------------------------------------- */
  typedef std::chrono::high_resolution_clock Time;
  typedef std::chrono::duration<float> fsec;
  auto start_clock=Time::now();
  timestepsize=param.getfloat("timestepsize");
  double area_err=0.0;
  for (int timestepcount=1; timestepcount<=param.getint("numtimesteps"); timestepcount++) {// Begin time loop
    /* ---------------------------------------------------------------------- */
    // Other exit conditions to break out of the time loop
    if ( param.present("maxsimtime") && simtime > param.getfloat("maxsimtime") ) break ;
    auto current_clock=Time::now();
    fsec fs=current_clock-start_clock;
    if ( param.present("maxwalltime") && fs.count()/3600.0>param.getfloat("maxwalltime") ) break;
    /* ---------------------------------------------------------------------- */

// --------------------------- Begin RK loop ------------------------------------
    {
    double dt=timestepsize;
    ScalarFieldType DP("DP", NP);
        size_t NP=NX*NY*NZ;
        ScalarFieldType K1("K1", NP);
        ScalarFieldType K2("K2", NP);
        ScalarFieldType K3("K3", NP);
        ScalarFieldType K4("K4", NP);

        Aztec<NX,NY,NZ>::calcRHS(D,V,K1);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = D(n)+0.5*dt*K1(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K2);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = D(n)+0.5*dt*K2(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K3);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = D(n)+1.0*dt*K3(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K4);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = D(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
        } );
    // DP=Aztec<NX,NY,NZ>::Advect(D ,V);
    if (timestepcount%param.getint("reinitializationfrequency")==0) {
    // if (err>0.05) {
       Ikat<NX, NY, NZ>::compute_distance(DP, 0.0, D);
    } else {
       Kokkos::parallel_for(NX*NY*NZ, KOKKOS_LAMBDA(const size_t& n) { D(n)=DP(n); } );
    }
    }
// ----------------------------- End RK loop ---------------------------------------

    simtime+=timestepsize;

// Update velocity for shear field test and calculate VOF -------------------
    // initialize.ShearFieldTestVelocity(NX,NY,NZ,V,simtime);
    ShearFieldTestVelocity(NX,NY,NZ,V,simtime);
    Gossamer<double,NX,NY,NZ,0,0,0,0,0,1>::fill_ghost(D,D_for_VOF);
    VOF=isosurface.compute_volume(D_for_VOF,0.0);
    double V_tot;
    Kokkos::parallel_reduce(NX*NY*(NZ+1), KOKKOS_LAMBDA(const size_t& n, double& V_) {
      V_+=VOF(n);
    }, V_tot);
    V_tot=boost::mpi::all_reduce(globalcomm, V_tot, std::plus<double>());
    area_err = std::fmax(std::fabs( (V_tot-Vo)/Vo ),area_err) ;
    //checkpoint under these conditions
    if( ( param.present("checkpointfrequency") && timestepcount%param.getint("checkpointfrequency")==0 )  ||
        ( param.present("checkpointinterval") && simtime>last_checkpoint_simtime+param.getfloat("checkpointinterval") ) ) {
          char timeext[20];
          sprintf(timeext,"%.5E", simtime);
          CollectiveWriteScalartoSingleFile("./data/SingleVortexD-"+std::string(timeext)+".dat", NX, NY, NZ, D);
          if(globalcomm.rank()==0) {
          FILE * bovfile = fopen(std::string("./data/SingleVortexD-"+std::string(timeext)+".bov").c_str(), "w");
          fprintf(bovfile, "DATA_FILE: SingleVortexD-%s.dat\n",timeext);
          fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
          fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
          fprintf(bovfile, "VARIABLE: D\n");
          fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                              grid.x(0),                 grid.y(0),                 grid.z(0));
          fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
              grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
          fclose(bovfile);
          }
    };
    /* ---------------------------------------------------------------------- */
  } // End time loop
  auto finish_clock=Time::now();
  fsec fs=finish_clock-start_clock;
  if(globalcomm.rank()==0) printf("Max mass error = %6.4f %%\n",100*area_err);
  if(globalcomm.rank()==0) printf("Time taken per step is %6.3f (secs) \n", fs.count()/param.getint("numtimesteps"));

  /* ---------------------------------------------------------------------- */
  Kokkos::finalize();
}

