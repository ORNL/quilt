#if !defined(BLOCKNX) || !defined(BLOCKNY) || !defined(BLOCKNZ)
#error BLOCKNX, BLOCKNY and BLOCKNZ have to be defined
#endif

#include <chrono>
#include "boost/mpi.hpp"
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "init/OneCylinder.h"
#include "FDM/Ikat.h"
#include "Hackmanite2D.h"
#include "IO/CollectiveSingleFile.h"

typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=BLOCKNX, NY=BLOCKNY, NZ=BLOCKNZ;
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

  int px=param.getint("px"),
      py=param.getint("py"),
      pz=param.getint("pz"); // #ranks in each direction

  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*(NX*px-1), -0.5*(NY*py-1), -0.5*(NZ*pz-1), 1.0, 1.0, 1.0);//Reinitialize for a 0,0,0 centered mesh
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
  // Begin initialization
  ScalarFieldType D("D", NP);
  {
  ScalarFieldType F("F", NP);
  initOneCylinder(NP, NX, NY, NZ, F);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D, 5.0);
  char timeext[20];
  sprintf(timeext,"%.5E", simtime);
  CollectiveWriteScalartoSingleFile("./data/D-"+std::string(timeext)+".dat", NX, NY, NZ, D);
  if(globalcomm.rank()==0) {
  FILE * bovfile = fopen(std::string("./data/D-"+std::string(timeext)+".bov").c_str(), "w");
  fprintf(bovfile, "DATA_FILE: D-%s.dat\n",timeext);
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

  /* ---------------------------------------------------------------------- */
  typedef std::chrono::high_resolution_clock Time;
  typedef std::chrono::duration<float> fsec;
  auto start_clock=Time::now();
  timestepsize=param.getfloat("timestepsize");
  for (int timestepcount=1; timestepcount<=param.getint("numtimesteps"); timestepcount++) {// Begin time loop
    /* ---------------------------------------------------------------------- */
    // Other exit conditions to break out of the time loop
    if ( param.present("maxsimtime") && simtime > param.getfloat("maxsimtime") ) break ;
    auto current_clock=Time::now();
    fsec fs=current_clock-start_clock;
    if ( param.present("maxwalltime") && fs.count()/3600.0>param.getfloat("maxwalltime") ) break;
    /* ---------------------------------------------------------------------- */
    // Begin RK loop
    {
    double dt=timestepsize;
    ScalarFieldType K1("K1", NP);
    ScalarFieldType K2("K2", NP);
    ScalarFieldType K3("K3", NP);
    ScalarFieldType K4("K4", NP);
    ScalarFieldType DP("DP", NP);

    Hackmanite2D<NX,NY>::calcRHS(D, K1);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
      DP(n) = D(n)+0.5*dt*K1(n);
    } );
    Hackmanite2D<NX,NY>::calcRHS(DP, K2);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
      DP(n) = D(n)+0.5*dt*K2(n);
    } );
    Hackmanite2D<NX,NY>::calcRHS(DP, K3);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
      DP(n) = D(n)+1.0*dt*K3(n);
    } );
    Hackmanite2D<NX,NY>::calcRHS(DP, K4);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
      DP(n) = D(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
    } );
    Ikat<NX, NY, NZ>::compute_distance(DP, 0.0, D, 5.0);
    }
    //End RK loop
    simtime+=timestepsize;
    /* ---------------------------------------------------------------------- */
    //checkpoint under these conditions
    if( ( param.present("checkpointfrequency") && timestepcount%param.getint("checkpointfrequency")==0 )  ||
        ( param.present("checkpointinterval") && simtime>last_checkpoint_simtime+param.getfloat("checkpointinterval") )       ) {
      char timeext[20];
      sprintf(timeext,"%.5E", simtime);
      last_checkpoint_simtime=simtime;
      CollectiveWriteScalartoSingleFile("./data/D-"+std::string(timeext)+".dat", NX, NY, NZ, D);
      if(globalcomm.rank()==0) {
      FILE * bovfile = fopen(std::string("./data/D-"+std::string(timeext)+".bov").c_str(), "w");
      fprintf(bovfile, "DATA_FILE: D-%s.dat\n",timeext);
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
  if(globalcomm.rank()==0) printf("Time taken per step is %6.3f (secs) \n", fs.count()/param.getint("numtimesteps"));

  /* ---------------------------------------------------------------------- */
  Kokkos::finalize();
}

