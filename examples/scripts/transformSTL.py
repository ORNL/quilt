#!/usr/bin/python
import sys
import math
import numpy
import stl
from stl import mesh

weave = mesh.Mesh.from_file('plain.stl')

#Rotate around Y-axis to swap X and Z
weave.rotate([0.0, 1.0, 0.0], math.radians(90.0))

minx=miny=minz=+1e50
for p in weave.points:
  minx = min(p[stl.Dimension.X], minx)
  miny = min(p[stl.Dimension.Y], miny)
  minz = min(p[stl.Dimension.Z], minz)

#Make the minimum to be zero in all 3 directions
weave.translate([-minx, -miny, -minz])

maxx=maxy=maxz=-1e50
for p in weave.points:
  maxx = max(p[stl.Dimension.X], maxx)
  maxy = max(p[stl.Dimension.Y], maxy)
  maxz = max(p[stl.Dimension.Z], maxz)

sys.stdout.write("STL max x/y/z are %12.9e %12.9e %12.9e\n" % ( maxx, maxy, maxz));

weave.save('plainT.stl')
