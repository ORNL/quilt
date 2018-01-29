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
#include "Duftite.h"

typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=32, NY=32, NZ=32;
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

  int opt; std::string bovinitfile, inputfile;
  while ((opt = getopt(argc, argv, "i:b:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    case 'b':
      bovinitfile=std::string(optarg);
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

  double xmin=param.getfloat("xmin");
  double delx=param.getfloat("delx");
  double dely=param.getfloat("dely");
  double delz=param.getfloat("delz");
  grid=Greige(xmin, 0.0, 0.0, delx, dely, delz);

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

  Kokkos::initialize();
  if(globalcomm.rank()==0) Kokkos::DefaultExecutionSpace::print_configuration(std::cout);

  /* ---------------------------------------------------------------------- */
  // Begin initialization
  ScalarFieldType D("D", NP);
  {
  ScalarFieldType F("F", NP);
  CollectiveReadScalarfromSingleFile(bovinitfile, NX, NY, NZ, F);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D);
  }
  ScalarFieldType P("P", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    P(n)=0.0;
  } );
  /* ---------------------------------------------------------------------- */

  typedef std::chrono::high_resolution_clock Time;
  typedef std::chrono::duration<float> fsec;
  auto start_clock=Time::now();

  Duftite<NX,NY,NZ>::solve(D,P);

  auto finish_clock=Time::now();
  fsec fs=finish_clock-start_clock;
  if(globalcomm.rank()==0) printf("Time taken per %6.3f (secs) \n", fs.count());

  CollectiveWriteScalartoSingleFile("./data/P.dat", NX, NY, NZ, P);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("./data/P.bov", NX, NY, NZ, "P.dat", "P");

  /* ---------------------------------------------------------------------- */
  Kokkos::finalize();
}

