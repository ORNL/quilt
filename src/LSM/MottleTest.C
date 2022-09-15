#include <stdio.h>
#include <random>
#include <boost/serialization/vector.hpp>

#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "LSM/Mottle.h"
#include "init/Sphere.h"
#include "analysis/Stammel.h"
#include "IO/CollectiveSingleFile.h"

const int NX=72, NY=48, NZ=72;
const int px=2 , py=3 , pz=2 ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("periodic_x", "false");
  param.set("periodic_y", "true");
  param.set("periodic_z", "true");
  param.set("delx", "1.0");
  param.set("dely", "1.0");
  param.set("delz", "1.0");

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  if(globalcomm.rank()==0) printf("Initializing...\n");

  // Rank 0 chooses random centers and radii for ns spheres and broadcasts
  const int ns=30;
  std::vector<double> xc(ns), yc(ns), zc(ns), rr(ns);
  if(globalcomm.rank()==0) {
    std::default_random_engine RNgenerator;
    RNgenerator.seed(203);
    std::uniform_real_distribution<double> xdist(grid.x(0), grid.x(NX*px-1));
    std::uniform_real_distribution<double> ydist(grid.y(0), grid.y(NY*py-1));
    std::uniform_real_distribution<double> zdist(grid.z(0), grid.z(NZ*pz-1));
    std::uniform_real_distribution<double> rdist( 6.0, 30.0);
    std::generate(xc.begin(), xc.end(), [&](){return xdist(RNgenerator); });
    std::generate(yc.begin(), yc.end(), [&](){return ydist(RNgenerator); });
    std::generate(zc.begin(), zc.end(), [&](){return zdist(RNgenerator); });
    std::generate(rr.begin(), rr.end(), [&](){return rdist(RNgenerator); });
  }
  broadcast(globalcomm, xc, 0);
  broadcast(globalcomm, yc, 0);
  broadcast(globalcomm, zc, 0);
  broadcast(globalcomm, rr, 0);

  Yarn::ScalarFieldType F("F", NP);
  Yarn::ScalarFieldType D("D", NP);
  { int i=0;
    double loc[3]={xc.at(i), yc.at(i), zc.at(i)};
    initSphere(NP, NX, NY, NZ, D, loc, rr.at(i));
  }
  for(int i=1; i<ns; i++) {
    using Kokkos::Experimental::min;
    double loc[3]={xc.at(i), yc.at(i), zc.at(i)};
    initSphere(NP, NX, NY, NZ, F, loc, rr.at(i));
    Kokkos::parallel_for(NP ,KOKKOS_LAMBDA(const size_t &n) { D(n)=min(D(n),F(n)); } );
  }

  Kokkos::View<int *> C("C", NP);
  Mottle<NX,NY,NZ>::colorize(D, C);

  //Run some statistics on the colorization
  int cmax;
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, int &lmax) {
    lmax = Kokkos::Experimental::max(lmax, C(n));
  }, Kokkos::Max<int>(cmax) );
  cmax=boost::mpi::all_reduce(globalcomm, cmax, boost::mpi::maximum<int>());
  if(globalcomm.rank()==0) printf("Mottle found %d distinct colors\n", cmax+1);

  Kokkos::View<bool *> cn("cn", NP);
  Yarn::ScalarFieldType wt("wt", NP);
  Kokkos::parallel_for(NP ,KOKKOS_LAMBDA(const size_t &n) { wt(n)=1.0; } );
  for(int i=0; i<=cmax; i++) {
    Kokkos::parallel_for(NP ,KOKKOS_LAMBDA(const size_t &n) { if(C(n)==i) cn(n)=true; else cn(n)=false;} );
    double sum=Stammel<NX,NY,NZ>::sum_xyz(wt, cn, wt);
    if(globalcomm.rank()==0) printf("Color %4d found in %15.0f cells\n", i, sum);
  }

  Yarn::ScalarFieldType S("S", NP);
  Kokkos::parallel_for(NP ,KOKKOS_LAMBDA(const size_t &n) { S(n)=C(n); } );

  CollectiveWriteScalartoSingleFile("MottleD.dat", NX, NY, NZ, D);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("MottleD.bov", NX, NY, NZ, "MottleD.dat", "D");

  CollectiveWriteScalartoSingleFile("MottleS.dat", NX, NY, NZ, S);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("MottleS.bov", NX, NY, NZ, "MottleS.dat", "S");

  if(globalcomm.rank()==0) printf("Done.\n");
  return(0);
}

