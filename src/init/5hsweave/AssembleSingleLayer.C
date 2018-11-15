#include <fstream>
#include "FDM/Pique.h"

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){

  const int NX=120, NY=2400, NZ=2400;

  double *Da=new double[NX*NY*NZ];
  double *Di=new double[NX*NY*NZ/5];
  Pique<double> Dq(Da, NX, NY, NZ);
  Pique<double> Dr(Di, NX, NY/5, NZ);
  Pique<double> Df(Di, NX, NY, NZ/5);

  for(size_t n=0; n<NX*NY*NZ; n++){
    Da[n]=1e30;
  }

  for(int m=0; m<5; m++) {
    char filename[100];
    sprintf(filename, "warp%1d/stlD.dat", m);
    printf("%s\n", filename);
    std::fstream file;
    file.open(filename, std::ios::in | std::ios::binary);
    file.read((char*)Di, NX*NY/5*NZ*sizeof(double));
    file.close();
    for(int k=0; k<NZ; k++) {
      for(int j=0; j<NY/5; j++) {
        for(int i=0; i<NX; i++) {
          Dq(i,m*NY/5+j,k)=std::min(Dq(i,m*NY/5+j,k), Dr(i,j,k));
        }
      }
    }
  }

  for(int m=0; m<5; m++) {
    char filename[100];
    sprintf(filename, "weft%1d/stlD.dat", m);
    printf("%s\n", filename);
    std::fstream file;
    file.open(filename, std::ios::in | std::ios::binary);
    file.read((char*)Di, NX*NY*NZ/5*sizeof(double));
    file.close();
    for(int k=0; k<NZ/5; k++) {
      for(int j=0; j<NY; j++) {
        for(int i=0; i<NX; i++) {
          Dq(i,j,m*NZ/5+k)=std::min(Dq(i,j,m*NZ/5+k), Df(i,j,k));
        }
      }
    }
  }

  {
    std::fstream file;
    file.open("SingleLayer.dat", std::ios::out | std::ios::binary);
    file.write((char*)Da, NX*NY*NZ*sizeof(double));
    file.close();
  }

  delete[] Da;
  delete[] Di;

}

