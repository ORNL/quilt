#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "FDM/ENO2.h"
#include "FDM/Upwind1.h"
#include "FDM/Upwind2.h"
#include "analysis/Hedron.h"
#include "init/Sphere.h"

struct calcmax {
      Yarn::ScalarFieldType S;
      typedef double value_type;
      calcmax(Yarn::ScalarFieldType S_) : S(S_) {};
 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t i, double &maxS) const {
        if(maxS<S(i)) maxS=S(i);
      }
      KOKKOS_INLINE_FUNCTION
      void init(double &maxS) const {
        maxS=0.0;
      }
      KOKKOS_INLINE_FUNCTION
      void join(volatile double &maxS, volatile const double &S) const {
        if(maxS>S) maxS=S;
      }
};

const int NX=50, NY=57, NZ=62;
const size_t NP = NX*NY*NZ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;

  param.set("periodic_x","true");
  param.set("periodic_y","true");
  param.set("periodic_z","true");

  param.set("px","2");
  param.set("py","2");
  param.set("pz","2");

  param.set("delx","1.0");
  param.set("dely","1.0");
  param.set("delz","1.0");

  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), -0.5*delz*(NZ*pz-1), delx, dely, delz);

// Init and write "F"
  Yarn::ScalarFieldType F  ("F"  , NP);
  const double R=0.2564357*NX*px*delx;
  initSphere(NP,NX,NY,NZ,F,R);

  Yarn::ScalarFieldType H("H", NP);
  Hopsack<NX,NY,NZ>::d2fdn2(F,H);

  Yarn::ScalarFieldType U_H("Unsigned_H", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
    U_H(n)=std::fabs(H(n));
    if(std::fabs(F(n))>10.0*delx) U_H(n)=0.0;
  } );

  double err;
  Kokkos::parallel_reduce(NP, calcmax(U_H), err);
  boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());

  if(globalcomm.rank()==0) printf("Max error in Hessian = % 6e\n", err);
  if( err<0.01 ) return (0);
  return(1);
}

