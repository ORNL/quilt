#include <fstream>
#include "FDM/Pique.h"

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){

  const int NX=120, NY=2400, NZ=2400;

  double *Da=new double[NX*NY*NZ];
  double *Di=new double[NX*NY*NZ];
  Pique<double> Dq(Da, NX, NY, NZ);
  Pique<double> Dr(Di, NX, NY, NZ);

  std::fstream file;
  file.open("SingleLayer.dat", std::ios::in | std::ios::binary);
  file.read((char*)Da, NX*NY*NZ*sizeof(double));
  file.close();

  for(int m=0; m<10; m++) {
    char filename[100];
    sprintf(filename, "Layer%02d.dat", m);
    printf("%s\n", filename);
    for(int k=0; k<NZ; k++) {
      for(int j=0; j<NY; j++) {
        for(int i=0; i<NX; i++) {
          Dr(i,j,k)=Dq(i,(j+NY-m*NY/10)%NY,(k+NZ-m*NZ/10)%NZ);
        }
      }
    }
    file.open(filename, std::ios::out | std::ios::binary);
    file.write((char*)Di, NX*NY*NZ*sizeof(double));
    file.close();
  }

  delete[] Da;
  delete[] Di;
}

