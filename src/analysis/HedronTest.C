#include <chrono>
#include <stdio.h>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include "Utils.h"
#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Gossamer.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "Hedron.h"
#include "Tricot.h"
#include "init/initF.h"
#include "init/Sphere.h"

const int NX=101, NY=101, NZ=101;
const int px=1, py=1, pz=1;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;
double simtime=0.0;

template<typename T>
struct parallel_sum {
  Kokkos::View<T *> V;
  typedef T value_type;
  parallel_sum (Kokkos::View<T *> V_) : V(V_) {};

  KOKKOS_INLINE_FUNCTION
  void operator()(const size_t n, T &sum) const { sum+=V(n); }

  KOKKOS_INLINE_FUNCTION
  void init(T &sum) const { sum=0.0; }

  KOKKOS_INLINE_FUNCTION 
  void join(volatile T &sum, volatile const T &V) const { sum+=V; }
};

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

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("periodic_x", "false");
  param.set("periodic_y", "false");
  param.set("periodic_z", "false");
  param.set("delx", "0.1");
  param.set("dely", "0.1");
  param.set("delz", "0.1");

  Kokkos::initialize();

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*(NX*px-1), -0.5*(NY*py-1), -0.5*(NZ*pz-1), 1.0, 1.0, 1.0);

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  Yarn::ScalarFieldType F("F", NP);
  initSphere(NP,NX,NY,NZ,F);

  Hedron<NX,NY,NZ> isosurface;
  Kokkos::View<double *> VOF("VOF", NP);
  VOF=isosurface.compute_volume(F,0.0);

  double Vtot=0.0;
  Kokkos::parallel_reduce(NP, parallel_sum<double>(VOF), Vtot);
  Vtot=boost::mpi::all_reduce(globalcomm, Vtot, std::plus<double>());
  if(globalcomm.rank()==0) printf("Total volume = %10.4f\n",Vtot);

  Kokkos::finalize();
  if (std::fabs(Vtot-267.946)/267.946<1e-3) return (0);
  return(1);
}
