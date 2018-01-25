#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Ikat.h"
#include "init/Ellipsoid.h"
#include "IBM/Ondine.h"
#include "IO/CollectiveSingleFile.h"

const int NX=24, NY=30, NZ=28;
const int px=2 , py=2 , pz=3 ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::initialize();

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("delx", "1.0");
  param.set("dely", "1.0");
  param.set("delz", "1.0");

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*(NX*px-1), -0.5*(NY*py-1), -0.5*(NZ*pz-1), 1.0, 1.0, 1.0);//Reinitialize for a 0,0,0 centered mesh

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  auto func = KOKKOS_LAMBDA(double x){return 1.37*x;};
  Yarn::ScalarFieldType D("D", NP);
  Yarn::ScalarFieldType P ("P", NP);
  if(globalcomm.rank()==0) printf("Initializing...\n");
  initEllipsoid(NP, NX, NY, NZ, D);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    D(n)-=50.0;
    P(n)=0.0;
    if(D(n)>0.0) P(n)=func(D(n));
  } );
  Ondine<NX,NY,NZ>::apply_ibc(P, D, 1.37);

  Kokkos::View<bool *> BB("BB", NP);
  Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);

  double err=0.0, cnt=0.0;
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
    if(D(n)<0.0 && BB(n)) lsum+=(P(n)-func(D(n)))*(P(n)-func(D(n)));
  }, err);
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
    if(D(n)<0.0 && BB(n)) lsum+=1.0;
  }, cnt);

  err=boost::mpi::all_reduce(globalcomm, err, std::plus<double>());
  cnt=boost::mpi::all_reduce(globalcomm, cnt, std::plus<double>());
  err=sqrt(err/cnt);

  if(globalcomm.rank()==0) printf("L2 err is %12.7e\n", err);
  Kokkos::finalize();
  if(err>1e-14) return(1);
  return(0);
}

