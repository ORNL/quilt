#include <fstream>
#include "boost/mpi.hpp"
#include "IO/Steel.h"
#include "FDM/Corduroy.h"
#include "FDM/Greige.h"
#include "RunParams.h"
#include "IO/CollectiveSingleFile.h"

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);

  int opt; std::string stlfile, inputfile;
  while ((opt = getopt(argc, argv, "i:s:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    case 's':
      stlfile=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i inputfile] [-s stlfile] \n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }

  Steel triangles;
  if(globalcomm.rank()==0) triangles=Steel(stlfile);
  broadcast(globalcomm, triangles, 0);
  if(triangles.size()==0) return(1);

  float xmin=+1e30, ymin=+1e30, zmin=+1e30;
  float xmax=-1e30, ymax=-1e30, zmax=-1e30;
  for(auto oneT: triangles) {
    for(int k=0; k<3; k++){
      auto v=oneT.vertex[k];
      if(v.x<xmin) xmin=v.x;
      if(v.x>xmax) xmax=v.x;
      if(v.y<ymin) ymin=v.y;
      if(v.y>ymax) ymax=v.y;
      if(v.z<zmin) zmin=v.z;
      if(v.z>zmax) zmax=v.z;
    }
  }

  if(globalcomm.rank()==0)
      printf("Geometry bounds are [xyz][min,max]= %13.5e %13.5e %13.5e %13.5e %13.5e %13.5e\n",
                            xmin, xmax, ymin, ymax, zmin, zmax);

  param=RunParams(globalcomm, inputfile);
  if(globalcomm.rank()==0) param.print();

  int NX=param.getint("NX");
  int NY=param.getint("NY");
  int NZ=param.getint("NZ");
  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz"); // #ranks in each direction
  cartcomm=Corduroy(globalcomm, px, py, pz);

  double dely=(ymax-ymin)/double(NY*py);
  double delx=(xmax-xmin)/double(NX*px);
  double delz=dely;
  grid=Greige(xmin, ymin, 0.5*(zmin+zmax)-0.5*(NZ*pz-1)*delz, delx, dely, delz);

  double *Da=new double[NX*NY*NZ];
  Pique<double> Dq(Da, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x=grid.x(cartcomm.x.rank()*NX+i);
        double y=grid.y(cartcomm.y.rank()*NY+j);
        double z=grid.z(cartcomm.z.rank()*NZ+k);
        Dq(i,j,k)=1e30;
        for(auto oneT: triangles) {
          auto n=oneT.normal;
          for(int m=0; m<3; m++) {
            auto v=oneT.vertex[m];
            int my=0, mz=0;
            double xvec=x-v.x;
            double yvec=y-v.y;
            double zvec=z-v.z;
            double d=sqrt(xvec*xvec+yvec*yvec+zvec*zvec);
            if( (xvec*n.x+yvec*n.y+zvec*n.z)<0 ) d=-d;
            if(std::abs(d)<std::abs(Dq(i,j,k))) Dq(i,j,k)=d;
          }
        }
      }
    }
  }

  CollectiveArraytoSingleFile('w', "stlD.dat", NX, NY, NZ, 1, Da);
  {
  FILE * bovfile = fopen("stlD.bov", "w");
  fprintf(bovfile, "DATA_FILE: stlD.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: D\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+12.9e %+12.9e %+12.9e\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+12.9e %+12.9e %+12.9e\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }
  delete[] Da;
}

