#include <stdio.h>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Burlap.h"
#include "FDM/Ikat.h"
#include "FDM/Suede.h"
#include "init/ConcentricCylinders.h"
#include "IO/CollectiveSingleFile.h"

const int NX=32, NY=32, NZ=32; //RSA TODO
const int px=2 , py=2 , pz=2 ;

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
  Yarn::ScalarFieldType D("D", NP);
  Kokkos::View<bool *> BB("BB", NP);
  Kokkos::View<bool *> BI("BI", NP);

  if(globalcomm.rank()==0) printf("Initializing...\n");
  initConcentricCylinders(NP, NX, NY, NZ, F);
  Ikat<NX, NY, NZ>::mark_bounding_nodes(F, 0.0, BB);
  Ikat<NX, NY, NZ>::compute_distance(F, 0.0, D);

  if(globalcomm.rank()==0) printf("Solving Bool field...\n");
  Burlap<NX,NY,NZ>::diffuse_extracell(F, 0.0, BI);

  Yarn::ScalarFieldType S ("S", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    S(n)=-1.0;
    if(BB(n)) {
      if(BI(n)) S(n)=1.0; else S(n)=0.0;
    }
  } );

  if(globalcomm.rank()==0) printf("Propagating velocity...\n");
  Suede<NX,NY,NZ>::propagate(D, S);

  CollectiveWriteScalartoSingleFile("BurlapD.dat", NX, NY, NZ, D);
  {
  FILE * bovfile = fopen("BurlapD.bov", "w");
  fprintf(bovfile, "DATA_FILE: BurlapD.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: D\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }

  CollectiveWriteScalartoSingleFile("BurlapS.dat", NX, NY, NZ, S);
  {
  FILE * bovfile = fopen("BurlapS.bov", "w");
  fprintf(bovfile, "DATA_FILE: BurlapS.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: S\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }
  if(globalcomm.rank()==0) printf("Done.\n");
  Kokkos::finalize();
  return(0);
}

