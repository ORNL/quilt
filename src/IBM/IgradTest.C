#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "IBM/Igrad.h"
#include "init/OneCylinder.h"

const int NX=80, NY=80, NZ=1;
const size_t NP = NX*NY*NZ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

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
        if(maxS<S) maxS=S;
      }
};

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;
 
  // Set params 
  param.set("px","2");
  param.set("py","2");
  param.set("pz","1");
  param.set("delx","0.025");
  param.set("dely","0.025");
  param.set("delz","0.025");
  param.set("periodic_x","true");
  param.set("periodic_y","true");
  param.set("periodic_z","true");
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*NX*px, -0.5*dely*NY*py, -0.5*delz*NZ*pz, delx, dely, delz);

  // Analytical distance and T
  Yarn::ScalarFieldType F     ("F"     , NP);
  Yarn::ScalarFieldType TP    ("TP"    , NP);
  Yarn::ScalarFieldType TN    ("TN"    , NP);

  // Numerical dTdn
  Yarn::ScalarFieldType dTP   ("dTP"   , NP);
  Yarn::ScalarFieldType dTN   ("dTN"   , NP);

  // Analytical dTdn
  Yarn::ScalarFieldType dTPA  ("dTPA"  , NP);
  Yarn::ScalarFieldType dTNA  ("dTNA"  , NP);

  // Bounding nodes
  Kokkos::View<bool *>  B     ("B"     , NP);

  Yarn::ScalarFieldType E ("E", NP);
  double err;

  // Init "F"
  {
    initOneCylinder(NP,NX,NY,NZ,F,0.49786);
    Ikat<NX,NY,NZ>::mark_bounding_nodes(F,0.0,B);
  }

  /* ------------------------------------------------------------------------ */
  // F>=0 
  /* ------------------------------------------------------------------------ */
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(F(n)>=0.0) {
        TP(n)   = exp(2.0*F(n))-1.0 ;
        dTPA(n) = 2.0 ;
      }
    } );
    Igrad<NX,NY,NZ>::get_interface_gradient(TP,F,dTP,0.0,false );
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(B(n) && F(n)>=0.0) E(n)=std::fabs(dTP(n)-dTPA(n));
      else E(n)=0.0;
    } );
    Kokkos::parallel_reduce(NP, calcmax(E), err);
    boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) printf("Err in F>=0 % 6e\n", err);
    if(err>0.1) return(1);
  /* ------------------------------------------------------------------------ */

  /* ------------------------------------------------------------------------ */
  // F< 0
  /* ------------------------------------------------------------------------ */
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(F(n)< 0.0) {
        TN(n)   = exp(-2.0*F(n))-1.0 ;
        dTNA(n) = -2.0 ;
      }
    } );
    Igrad<NX,NY,NZ>::get_interface_gradient(TN,F,dTN,0.0,true  );
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(B(n) && F(n)< 0.0) E(n)=std::fabs(dTN(n)-dTNA(n));
      else E(n)=0.0;
    } );
    Kokkos::parallel_reduce(NP, calcmax(E), err);
    boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) printf("Err in F< 0 % 6e\n", err);
    if(err>0.1) return(1);
  /* ------------------------------------------------------------------------ */

  return(0);
}

