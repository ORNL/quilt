#include <string>
#include <unistd.h>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <boost/filesystem.hpp>
#include <silo.h>

int main(int argc, char *argv[]){
  int opt; std::string stlfilename, silofilename;
  while ((opt = getopt(argc, argv, "i:s:")) != -1) {
    switch (opt) {
    case 'i':
      silofilename=std::string(optarg);
      break;
    case 's':
      stlfilename=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i silofile] [-s stlfile] \n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }

  if(silofilename.empty()) return(1);
  if( stlfilename.empty()) stlfilename=boost::filesystem::path(silofilename).stem().string()+".stl";

  uint32_t nTriangles=0;
  DBfile *silofile=DBOpen(silofilename.c_str(), DB_UNKNOWN, DB_READ);
  DBtoc  *silotoc =DBGetToc(silofile);
  for(int n=0; n<silotoc->ndir; n++) {
    DBSetDir(silofile, silotoc->dir_names[n]);
    silotoc =DBGetToc(silofile);
    DBucdmesh *mesh=DBGetUcdmesh(silofile, silotoc->ucdmesh_names[0]);
    nTriangles+=mesh->zones->nzones;
    DBSetDir(silofile, "/");
    silotoc =DBGetToc(silofile);
  }

  printf("nTriangles is: %6d\n", nTriangles);
  if(!nTriangles) return(0);
  std::ofstream stlfile(stlfilename.c_str(), std::ios::binary);
  char header[80];
  std::strncpy(header, ("ConvertSilo2STL "+boost::filesystem::path(silofilename).filename().string()).c_str(), 79);
  stlfile.write(header, sizeof(header));
  stlfile.write((char*) &nTriangles,sizeof(nTriangles));

  for(int n=0; n<silotoc->ndir; n++) {
    DBSetDir(silofile, silotoc->dir_names[n]);
    silotoc =DBGetToc(silofile);
    DBucdmesh *mesh=DBGetUcdmesh(silofile, silotoc->ucdmesh_names[0]);
    double *xc=(double*)mesh->coords[0];
    double *yc=(double*)mesh->coords[1];
    double *zc=(double*)mesh->coords[2];
    for(int i=0; i<3*mesh->zones->nzones; i++) {
      float normal[3]={0, 0, 0};
      if(i%3==0) stlfile.write((char*)normal, sizeof(normal));
      float x=xc[mesh->zones->nodelist[i]];
      float y=yc[mesh->zones->nodelist[i]];
      float z=zc[mesh->zones->nodelist[i]];
      stlfile.write((char*)(&x), sizeof(x));
      stlfile.write((char*)(&y), sizeof(y));
      stlfile.write((char*)(&z), sizeof(z));
      uint16_t a=0;
      if(i%3==2) stlfile.write((char*)(&a), sizeof(a));
    };
    DBSetDir(silofile, "/");
    silotoc =DBGetToc(silofile);
  }
  return(0);
}
