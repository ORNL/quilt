#include "Steel.h"
#include <fstream>

/* ---------------------------------------------------------------------- */
Steel::Steel(std::string stlfile) {
  char buffer[80];
  uint32_t num_triangles;
  short attr;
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
    vec3d n(x,y,z);
    n=n/n.norm(); //Normalize to unit vector
    vec3d v[3];
    for(int k=0; k<3; k++){
      fp.read((char *)&x, 4);
      fp.read((char *)&y, 4);
      fp.read((char *)&z, 4);
      v[k]=vec3d(x,y,z);
    }
    fp.read((char *)&attr, 2);
    addTriangle(v, n);
  }
  fp.close();
}

/* ---------------------------------------------------------------------- */
Steel::Steel(const Steel S, double d) {
  d=std::abs(d);
  for(auto oneT: S) {
    vec3d v[3], n;
    for(int k=0; k<3; k++) v[k]=oneT.vertex[k];
    n=oneT.normal;
    addTriangle(v, n, d);
  }
}

/* ---------------------------------------------------------------------- */
void Steel::addTriangle(vec3d v[3], vec3d n) {
  tri3 oneT;
  oneT.normal=n;
  oneT.centroid=vec3d(0.0,0.0,0.0);
  for(int k=0; k<3; k++) {
    oneT.vertex[k]=v[k];
    oneT.centroid(0,0) +=oneT.vertex[k](0,0)/3.0;
    oneT.centroid(1,0) +=oneT.vertex[k](1,0)/3.0;
    oneT.centroid(2,0) +=oneT.vertex[k](2,0)/3.0;
  }
  this->push_back(oneT);
}

/* ---------------------------------------------------------------------- */
void Steel::addTriangle(vec3d v[3], vec3d n, double d) {
  double s[3] = {
       (v[0]-v[1]).norm(),
       (v[1]-v[2]).norm(),
       (v[2]-v[0]).norm() };

  double smax=-1e30;
  int kmax=0;
  for(int k=0; k<3; k++) if(s[k]>smax) { smax=s[k]; kmax=k; }
  if(smax<d) { addTriangle(v, n); return; }

  vec3d w1[3], w2[3];
  for(int k=0; k<3; k++) w1[k]=w2[k]=v[k];
  if(kmax==0) w1[1]=w2[0]=0.5*(v[0]+v[1]);
  if(kmax==1) w1[2]=w2[1]=0.5*(v[1]+v[2]);
  if(kmax==2) w1[0]=w2[2]=0.5*(v[2]+v[0]);
  addTriangle(w1, n, d);
  addTriangle(w2, n, d);
}

