#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "FDM/Gotham.h"
#include "init/OneCylinder.h"
#include "FDM/Fence.h"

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
  param.set("delx","0.05");
  param.set("dely","0.05");
  param.set("delz","0.05");
  param.set("periodic_x","false");
    param.set("bc_x_lft","dirichlet");
    param.set("xl_val","0.0");
    param.set("bc_x_rgt","dirichlet");
    param.set("xr_val","0.0");
  param.set("periodic_y","false");
    param.set("bc_y_lft","dirichlet");
    param.set("yl_val","0.0");
    param.set("bc_y_rgt","dirichlet");
    param.set("yr_val","0.0");
  param.set("periodic_z","true");
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*NX*px, -0.5*dely*NY*py, 0.0, delx, dely, delz);

  Yarn::ScalarFieldType F     ("F"     , NP);
  Yarn::ScalarFieldType T     ("T"     , NP);
  Yarn::ScalarFieldType ddT   ("ddT"   , NP);
  Yarn::ScalarFieldType ddTA  ("ddTA"  , NP);
  Kokkos::View<bool *>  B     ("B"     , NP);

  const double R = 0.49786 ;
  initOneCylinder(NP,NX,NY,NZ,F,R);
  Ikat<NX,NY,NZ>::mark_bounding_nodes(F,0.0,B);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
    T(n)    = F(n);
    ddTA(n) = 1./(F(n)+R+1e-12);
  } );

  /* ------------------------------------------------------------------------ */
  // calcRHS 
  /* ------------------------------------------------------------------------ */
    Gotham<NX,NY,NZ>::calcRHS(F,T,0.0,ddT);
    Fence<NX,NY,NZ>::apply_bc(ddT );
    Fence<NX,NY,NZ>::apply_bc(ddTA);
    { 
      Yarn::ScalarFieldType E ("E", NP);
      double err;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        if(B(n) && F(n)>=0.0) E(n)=std::fabs(ddT(n)-ddTA(n));
        else E(n)=0.0;
      } );
      Kokkos::parallel_reduce(NP, calcmax(E), err);
      boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
      if(globalcomm.rank()==0) printf("Err at bounding nodes F>=0             % 6e\n", err);
      if(err>0.1) return(1);
    }
    {
      Yarn::ScalarFieldType E ("E", NP);
      double err;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        if(B(n) && F(n)< 0.0) E(n)=std::fabs(ddT(n)-ddTA(n));
        else E(n)=0.0;
      } );
      Kokkos::parallel_reduce(NP, calcmax(E), err);
      boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
      if(globalcomm.rank()==0) printf("Err at bounding nodes F< 0             % 6e\n", err);
      if(err>0.1) return(1);
    }
    { 
      Yarn::ScalarFieldType E ("E", NP);
      double err;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        if(!B(n) && F(n)>=0.0) E(n)=std::fabs(ddT(n)-ddTA(n));
        else E(n)=0.0;
      } );
      Kokkos::parallel_reduce(NP, calcmax(E), err);
      boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
      if(globalcomm.rank()==0) printf("Err at interior nodes F>=0             % 6e\n", err);
      if(err>0.1) return(1);
    }
    {
      Yarn::ScalarFieldType E ("E", NP);
      double err;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        if(!B(n) && F(n)< 0.0 && std::fabs(F(n))<5.0*delx) E(n)=std::fabs(ddT(n)-ddTA(n));
        else E(n)=0.0;
      } );
      Kokkos::parallel_reduce(NP, calcmax(E), err);
      boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
      if(globalcomm.rank()==0) printf("Err at interior nodes F< 0 && |F|<5*dx % 6e\n", err);
      if(err>0.1) return(1);
    }
  /* ------------------------------------------------------------------------ */

  return(0);
}

