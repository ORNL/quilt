#include <stdio.h>
#include <iostream>
#include <fstream>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/archive/xml_oarchive.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/nvp.hpp>
#include "Utils.h"
#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "analysis/Tricot.h"
#include "init/Sphere.h"
#include "analysis/Stammel.h"

const int NX= 47, NY= 57, NZ= 45;
const int px=2, py=2, pz=2;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("periodic_x", "false");
  param.set("periodic_y", "false");
  param.set("periodic_z", "false");
  param.set("delx", "0.1");
  param.set("dely", "0.1");
  param.set("delz", "0.1");

  double delx=param.getfloat("delx");
  double dely=param.getfloat("dely");
  double delz=param.getfloat("delz");

  Kokkos::initialize();

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), -0.5*delz*(NZ*pz-1), delx, dely, delz);

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  Yarn::ScalarFieldType F("F", NP);
  initSphere(NP,NX,NY,NZ,F);
  double pi=4.0*atan(1.0);
  double rc=0.4*(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  double Aact=4.0    *pi*rc*rc   ;

  Tricot<NX,NY,NZ> isosurf(F, 0.0);
  Yarn::ScalarFieldType SA=isosurf.ComputeSurfaceAverage();

  double Atot=0.0;
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t &n, double &lsum) {
    lsum+=SA(n);
  }, Atot);
  Atot=boost::mpi::all_reduce(globalcomm, Atot, std::plus<double>());

  double err=std::fabs(Atot-Aact)/Aact;
  if(globalcomm.rank()==0) printf("Area  = %10.6e\tActual= %10.6e\tError = %10.6e\n",Atot, Aact, err);

  Kokkos::finalize();
  if (err<1e-3) return (0);
  return(1);
}
