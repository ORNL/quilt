#ifndef STEEL_H
#define STEEL_H
#include <string>
#include <vector>
#include <boost/serialization/access.hpp>
#include <boost/serialization/base_object.hpp>

struct vec3{
    float x, y, z;
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & x;
      ar & y;
      ar & z;
    }
};

struct tri3{
    vec3 normal;
    vec3 centroid;
    vec3 vertex[3];
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & normal;
      ar & centroid;
      ar & vertex;
    }
};

class Steel : public std::vector<tri3> {
  public:
    Steel() = default;
    Steel(std::string stlfile);
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & boost::serialization::base_object<std::vector<tri3>>(*this);
    }
};

#endif

