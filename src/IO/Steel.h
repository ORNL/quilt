#ifndef STEEL_H
#define STEEL_H
#include <string>
#include <vector>
#include <boost/serialization/access.hpp>
#include <boost/serialization/base_object.hpp>

template<typename T>
struct vec3{
    static_assert(std::is_floating_point<T>::value, "T in vec3 must be a floating point");
    T x, y, z;
    friend class boost::serialization::access;
    template<class Archive>
    void serialize(Archive & ar, const unsigned int version) {
      ar & x;
      ar & y;
      ar & z;
    }
};

struct tri3{
    vec3<float> normal;
    vec3<double> centroid;
    vec3<float> vertex[3];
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

