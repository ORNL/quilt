#ifndef STEEL_H
#define STEEL_H

#include <math.h>
#include <string>
#include <vector>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/access.hpp>
#include <boost/serialization/base_object.hpp>

#include <boost/serialization/array.hpp>
#define EIGEN_DENSEBASE_PLUGIN "IO/EigenDenseBaseAddons.h"
#include <Eigen/Dense>

typedef Eigen::Vector3f vec3d;

struct tri3{
    vec3d normal;
    vec3d centroid;
    vec3d vertex[3];
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & normal;
      ar & centroid;
      ar & vertex;
   }
};

class Steel : public std::vector<tri3> {
  private:
    void addTriangle(vec3d v[3], vec3d n);
    void addTriangle(vec3d v[3], vec3d n, double d);
  public:
    Steel() = default;
    Steel(std::string stlfile);
    Steel(const Steel S, double d);
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & boost::serialization::base_object<std::vector<tri3>>(*this);
    }
};

#endif

