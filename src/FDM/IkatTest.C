#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "analysis/Tricot.h"
#include "FDM/Ikat.h"
#include "init/TwoCylinders.h"

const int NX=24, NY=16, NZ=14;
const int px=3 , py=3 , pz=2 ;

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
  param.set("periodic_x", "false");
  param.set("periodic_y", "true");
  param.set("periodic_z", "true");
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

  Yarn::ScalarFieldType F("F", NP);
  initTwoCylinders(NP, NX, NY, NZ, F);
  CollectiveWriteScalartoSingleFile("ikatF.dat", NX, NY, NZ, F);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ikatF.bov", NX, NY, NZ, "ikatF.dat", "F");

  Yarn::ScalarFieldType D("D", NP);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D);

  CollectiveWriteScalartoSingleFile("ikatD.dat", NX, NY, NZ, D);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ikatD.bov", NX, NY, NZ, "ikatD.dat", "D");

  Kokkos::finalize();
  return(0);
}

