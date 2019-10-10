#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "FDM/Faze.h"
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
  const double ks = 0.5, gs = 1.0;
  const double kl = 2.0, gl = 3.0;
  param.set("solid_thermal_conductivity"  , std::to_string(ks));
  param.set("liquid_thermal_conductivity" , std::to_string(kl));
  param.set("latent_heat"                 , "1.0");

  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*NX*px, -0.5*dely*NY*py, -0.5*delz*NZ*pz, delx, dely, delz);

  Yarn::ScalarFieldType D     ("D"     , NP);
  Yarn::ScalarFieldType T     ("T"     , NP);
  Yarn::ScalarFieldType S     ("S"     , NP);
  Yarn::ScalarFieldType TI    ("TI"    , NP);

  // Bounding nodes
  Kokkos::View<bool *>  B     ("B"     , NP);

  Yarn::ScalarFieldType E ("E", NP);
  double err;

  const double R = 0.49786 ;
  const double gamma = 1.0;
  const double Tia = -gamma/R;
  const double Sa = ks*gs - kl*gl;

  // Init "F"
  {
    initOneCylinder(NP,NX,NY,NZ,D,R);
    Ikat<NX,NY,NZ>::mark_bounding_nodes(D,0.0,B);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(D(n)>0.0) T(n) = Tia + tanh(gl*D(n)); // tanh profile in liquid
      else         T(n) = Tia + gs*D(n);       // linear in solid
      TI(n)=0.0;
    } );
  }

  /* ------------------------------------------------------------------------ */
  // Interface temperature
  /* ------------------------------------------------------------------------ */
    FazeProp A(gamma);
    Faze<NX,NY,NZ>::get_interface_temperature(D,TI,S,A);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(B(n)) E(n)=std::fabs( (TI(n)-Tia)/Tia );
      else E(n)=0.0;
    } );
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
      lmax = std::fmax(lmax, E(n));
    }, Kokkos::Max<double>(err) );
    err=boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) printf("Err in interface temperature: % 6e\n", err);
    if(err>0.01) return(1);
  /* ------------------------------------------------------------------------ */

  /* ------------------------------------------------------------------------ */
  // Interface speed 
  /* ------------------------------------------------------------------------ */
    Faze<NX,NY,NZ>::get_interface_speed_at_bounding_nodes(D,T,Tia,S); 
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      if(B(n)) E(n)=std::fabs( (S(n)-Sa)/Sa );
      else E(n)=0.0;
    } );
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
      lmax = std::fmax(lmax, E(n));
    }, Kokkos::Max<double>(err) );
    err=boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
    if(globalcomm.rank()==0) printf("Err in interface speed      : % 6e\n", err);
    if(err>0.01) return(1);
  /* ------------------------------------------------------------------------ */

  return(0);
}

