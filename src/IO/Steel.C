#include "Steel.h"
#include <fstream>

/* ---------------------------------------------------------------------- */
Steel::Steel(std::string stlfile) {
  char buffer[80];
  uint32_t num_triangles;
  short attr;
  tri3 oneT;
  std::ifstream fp(stlfile, std::ios::in | std::ios::binary);
  if(!fp) { printf("Error opening stl file: %s\n",stlfile.c_str()); exit(EXIT_FAILURE); }
  fp.read(buffer, 80);
  printf("STL File header: \"%s\"\n",buffer);
  fp.read((char *)&num_triangles, 4);
  printf("Number of triangles in STL file = %4u\n", num_triangles);
  this->reserve(num_triangles);
  for(int i=0; i<num_triangles; i++){
    float x, y, z;
    fp.read((char *)&x, 4);
    fp.read((char *)&y, 4);
    fp.read((char *)&z, 4);
    oneT.normal=vec3d(x,y,z);
    oneT.normal=oneT.normal/oneT.normal.norm();
    oneT.centroid=vec3d(0.0,0.0,0.0);
    for(int k=0; k<3; k++){
      fp.read((char *)&x, 4);
      fp.read((char *)&y, 4);
      fp.read((char *)&z, 4);
      oneT.vertex[k]=vec3d(x,y,z);
      oneT.centroid(0,0) +=oneT.vertex[k](0,0)/3.0;
      oneT.centroid(1,0) +=oneT.vertex[k](1,0)/3.0;
      oneT.centroid(2,0) +=oneT.vertex[k](2,0)/3.0;
    }
    fp.read((char *)&attr, 2);
    this->push_back(oneT);
  }
  fp.close();
}


