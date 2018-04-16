#include <chrono>
#include <sstream>
#include <iomanip>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/archive/xml_oarchive.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/nvp.hpp>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "IO/CollectiveSingleFile.h"
#include "Hackmanite.h"
#include "Duftite.h"
#include "analysis/Tricot.h"
#include "analysis/Hedron.h"
#include "analysis/Stammel.h"

typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;
typedef Kokkos::View<bool *>  BoolYNFieldType;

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
void GrowAnalysis(std::string timeext, ScalarFieldType D, ScalarFieldType C) {
  CollectiveWriteScalartoSingleFile("./data/D-"+timeext+".dat", NX, NY, NZ, D);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("./data/D-"+timeext+".bov", NX, NY, NZ,
                                           "D-"+timeext+".dat", "D");
  CollectiveWriteScalartoSingleFile("./data/C-"+timeext+".dat", NX, NY, NZ, C);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("./data/C-"+timeext+".bov", NX, NY, NZ,
                                           "C-"+timeext+".dat", "C");

  size_t NG=(NX+1)*(NY+1)*(NZ+1);
  Yarn::ScalarFieldType G("G", NG);
  Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(D, G);
  Tricot<NX, NY, NZ> isosurf;
  isosurf.Triangulate(G, 0.0, NX+1, NY+1, NZ+1);
  isosurf.write_silo("tricotD-"+timeext);

  Hedron<NX,NY,NZ> volume;
  Kokkos::View<double *> VOF("VOF", NP);
  VOF=volume.compute_volume(D,0.0);

  std::ofstream ofs("Grow-"+timeext+".xml");
  boost::archive::xml_oarchive oa(ofs);

  oa & boost::serialization::make_nvp("simtime", simtime);

  std::vector<double> VOFx=Stammel<NX,NY,NZ>::sum_yz(VOF);
  std::vector<double> VOFxg;
  boost::mpi::all_gather(cartcomm.x, VOFx.data(), NX, VOFxg);
  oa & boost::serialization::make_nvp("VOFx", VOFxg);

  BoolYNFieldType cn("cn", NP);
  ScalarFieldType wt("wt", NP);
  Kokkos::parallel_for(NP ,KOKKOS_LAMBDA(const size_t &n) {
      wt(n)=1.0;
      if(D(n)>0.0) cn(n)=true;
  } );

  std::vector<double> Dx=Stammel<NX,NY,NZ>::sum_yz(wt, cn, wt);
  std::vector<double> Dxg;
  boost::mpi::all_gather(cartcomm.x, Dx.data(), NX, Dxg);
  oa & boost::serialization::make_nvp("Dx", Dxg);

  std::vector<double> Cx=Stammel<NX,NY,NZ>::sum_yz( C, cn, wt);
  std::vector<double> Cxg;
  boost::mpi::all_gather(cartcomm.x, Cx.data(), NX, Cxg);
  oa & boost::serialization::make_nvp("Cx", Cxg);
}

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
  ScalarFieldType C   ("C", NP);
  ScalarFieldType dCdn("d", NP);

  {
  ScalarFieldType F("F", NP);
  CollectiveReadScalarfromSingleFile(bovinitfile, NX, NY, NZ, F);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D);
  }

  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
       C(n)=1.0;
    dCdn(n)=0.0;
  } );
  Duftite<NX,NY,NZ>::solve(D, C, dCdn);

  std::stringstream ss;
  ss << std::setw(6) << std::setfill('0') << 0;
  GrowAnalysis(ss.str(), D, C);

  /* ---------------------------------------------------------------------- */
  typedef std::chrono::high_resolution_clock Time;
  typedef std::chrono::duration<float> fsec;
  auto start_clock=Time::now();
  if(globalcomm.rank()==0) printf(">------ %s %8d % 9e\n", Utils::now().c_str(), 0, simtime);
  timestepsize=param.getfloat("timestepsize");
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
    ScalarFieldType K1("K1", NP);
    ScalarFieldType K2("K2", NP);
    ScalarFieldType K3("K3", NP);
    ScalarFieldType K4("K4", NP);
    ScalarFieldType DP("DP", NP);

    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
      DP(n) = D(n);
    } );
    Duftite<NX,NY,NZ>::solve(DP, C, dCdn);
    Hackmanite<NX,NY,NZ>::calcRHS(DP, C, K1);

    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
      DP(n) = D(n)-0.5*dt*K1(n);
    } );
    Duftite<NX,NY,NZ>::solve(DP, C, dCdn);
    Hackmanite<NX,NY,NZ>::calcRHS(DP, C, K2);

    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
      DP(n) = D(n)-0.5*dt*K2(n);
    } );
    Duftite<NX,NY,NZ>::solve(DP, C, dCdn);
    Hackmanite<NX,NY,NZ>::calcRHS(DP, C, K3);

    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
      DP(n) = D(n)-1.0*dt*K3(n);
    } );
    Duftite<NX,NY,NZ>::solve(DP, C, dCdn);
    Hackmanite<NX,NY,NZ>::calcRHS(DP, C, K4);

    Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
      DP(n) = D(n)-dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
    } );
    Ikat<NX, NY, NZ>::compute_distance(DP, 0.0, D);
    Duftite<NX,NY,NZ>::solve(D, C, dCdn);
    }
    // ----------------------------- End RK loop ---------------------------------------
    simtime+=timestepsize;
    /* ---------------------------------------------------------------------- */
    std::stringstream ss;
    ss << std::setw(6) << std::setfill('0') << timestepcount;
    GrowAnalysis(ss.str(), D, C);
    /* ---------------------------------------------------------------------- */
    if(globalcomm.rank()==0) printf(">------ %s %8d % 9e\n", Utils::now().c_str(), timestepcount, simtime);
    /* ---------------------------------------------------------------------- */
  } // End time loop
  auto finish_clock=Time::now();
  fsec fs=finish_clock-start_clock;
  if(globalcomm.rank()==0) printf("Time taken per step is %6.3f (secs) \n", fs.count()/param.getint("numtimesteps"));

  /* ---------------------------------------------------------------------- */
  Kokkos::finalize();
}

