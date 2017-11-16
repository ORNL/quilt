#include "Steel.h"
#include <fstream>

/* ---------------------------------------------------------------------- */
Steel::Steel(std::string stlfile) {
  char buffer[80];
  uint32_t num_triangles;
  short attr;
  tri3 oneT;
  std::ifstream fp(stlfile, std::ios::in | std::ios::binary);
  if(!fp) { printf("Error opening STL file: %s\n",stlfile.c_str()); return;}
  printf("Reading from STL file: %s\n",stlfile.c_str());
  fp.read(buffer, 80);
  printf("STL File header: \"%s\"\n",buffer);
  fp.read((char *)&num_triangles, 4);
  printf("Number of triangles in STL file = %4u\n", num_triangles);
  this->reserve(num_triangles);
  for(int i=0; i<num_triangles; i++){
    fp.read((char *)&(oneT.normal.x), 4);
    fp.read((char *)&(oneT.normal.y), 4);
    fp.read((char *)&(oneT.normal.z), 4);
    oneT.centroid.x=oneT.centroid.y=oneT.centroid.z=0.0;
    for(int k=0; k<3; k++){
      fp.read((char *)&(oneT.vertex[k].x), 4);
      fp.read((char *)&(oneT.vertex[k].y), 4);
      fp.read((char *)&(oneT.vertex[k].z), 4);
      oneT.centroid.x +=oneT.vertex[k].x/3.0;
      oneT.centroid.y +=oneT.vertex[k].y/3.0;
      oneT.centroid.z +=oneT.vertex[k].z/3.0;
    }
    fp.read((char *)&attr, 2);
    this->push_back(oneT);
  }
  fp.close();
}


