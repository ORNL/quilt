#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Ikat.h"
#include "init/Sphere.h"
#include "IBM/Shayde.h"
#include "IO/CollectiveSingleFile.h"

const int NX=24, NY=30, NZ=28;
const int px=2 , py=2 , pz=3 ;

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

  Yarn::ScalarFieldType D ("D" , NP);
  Yarn::ScalarFieldType P ("P" , NP);
  Yarn::ScalarFieldType dP("dP", NP);
  Yarn::ScalarFieldType PS("PS", NP);

  if(globalcomm.rank()==0) printf("Initializing...\n");

  const double R=15.3124;
  const double p=1.23145; // p=1 is distance function
  auto   func = KOKKOS_LAMBDA(double x){ return pow(x+R,p)-pow(R,p) ; };
  auto d_func = KOKKOS_LAMBDA(double x){ return p*pow(x+R,p-1.0)    ; };
  initSphere(NP, NX, NY, NZ, D, R);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    P(n)=0.0;
    if(D(n)>0.0) {
       P(n) =   func(D(n));
      dP(n) = d_func(D(n));
    }
  } );

  Shayde<NX,NY,NZ>::get_surface_value(P, D, dP, PS);

  Kokkos::View<bool *> BB("BB", NP);
  Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);

  double err=0.0, cnt=0.0;
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
    if(BB(n)) lsum+=(PS(n)-func(0.0))*(PS(n)-func(0.0));
  }, err);
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
    if(BB(n)) lsum+=1.0;
  }, cnt);

  err=boost::mpi::all_reduce(globalcomm, err, std::plus<double>());
  cnt=boost::mpi::all_reduce(globalcomm, cnt, std::plus<double>());
  err=sqrt(err/cnt);

  if(globalcomm.rank()==0) printf("L2 err is %12.7e\n", err);
  if(err>1e-2) return(1);
  return(0);
}

