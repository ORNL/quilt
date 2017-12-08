#ifndef EIGENDENSEBASEADDONS_H
#define EIGENDENSEBASEADDONS_H

friend class boost::serialization::access;
template<class Archive>
void save(Archive & ar, const unsigned int version) const {
  derived().eval();
  typedef Eigen::Index Index;
  Index rows=derived().rows();
  Index cols=derived().cols();
  for(Index i=0; i<rows; i++) {
    for(Index j=0; j<cols; j++) {
      ar & derived().coeff(i,j);
    }
  }
}

template<class Archive>
void load(Archive & ar, const unsigned int version) {
  ar & boost::serialization::make_array(derived().data(), derived().size());
}

template<class Archive>
void serialize(Archive & ar, const unsigned int version) {
  boost::serialization::split_member(ar, *this, version);
}

#endif
