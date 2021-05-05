# trace generated using paraview version 5.9.0
# RSA to run this code from paraview do this: exec(open("script.py").read())

#### import the simple module from the paraview
from paraview.simple import *
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# create a new 'Legacy VTK Reader'
mygeomvtk = LegacyVTKReader(registrationName='mygeom.vtk', FileNames=['/Users/rsf/CodeWork/quilt/examples/vtkglyph/mygeom.vtk'])

# get active view
renderView1 = GetActiveViewOrCreate('RenderView')

# show data in view
mygeomvtkDisplay = Show(mygeomvtk, renderView1, 'GeometryRepresentation')

# init the 'PiecewiseFunction' selected for 'ScaleTransferFunction'
mygeomvtkDisplay.ScaleTransferFunction.Points = [-0.01124225479, 0.0, 0.5, 0.0, 0.05, 1.0, 0.5, 0.0]

# init the 'PiecewiseFunction' selected for 'OpacityTransferFunction'
mygeomvtkDisplay.OpacityTransferFunction.Points = [-0.01124225479, 0.0, 0.5, 0.0, 0.05, 1.0, 0.5, 0.0]

# hide data in view
Hide(mygeomvtk, renderView1)

# update the view to ensure updated data information
renderView1.Update()

# create a new 'Tensor Glyph'
tensorGlyph1 = TensorGlyph(registrationName='TensorGlyph1', Input=mygeomvtk,
    GlyphType='Sphere')
tensorGlyph1.Tensors = ['POINTS', 'ellipsoids']
tensorGlyph1.Scalars = [None, '1']
tensorGlyph1.ScaleFactor = 1.0

# init the 'Sphere' selected for 'GlyphType'
tensorGlyph1.GlyphType.Center = [0.0, 0.0, 0.0]
tensorGlyph1.GlyphType.Radius = 1.0
tensorGlyph1.GlyphType.ThetaResolution = 32
tensorGlyph1.GlyphType.StartTheta = 0.0
tensorGlyph1.GlyphType.EndTheta = 360.0
tensorGlyph1.GlyphType.PhiResolution = 32
tensorGlyph1.GlyphType.StartPhi = 0.0
tensorGlyph1.GlyphType.EndPhi = 180.0

# Properties modified on tensorGlyph1
tensorGlyph1.Scalars = ['POINTS', '1']

# show data in view
tensorGlyph1Display = Show(tensorGlyph1, renderView1, 'GeometryRepresentation')

# Properties modified on tensorGlyph1
tensorGlyph1.ExtractEigenvalues = 0

# update the view to ensure updated data information
renderView1.Update()

# RSA quit if slice is not needed
#quit()

# set active source
SetActiveSource(tensorGlyph1)

### Find bounds
bounds=mygeomvtk.GetDataInformation().GetBounds()
minx= bounds[0]
miny= bounds[2]
minz= bounds[4]
lenx= bounds[1]-bounds[0]
leny= bounds[3]-bounds[2]
lenz= bounds[5]-bounds[4]
cenx=(bounds[1]+bounds[0])*0.5
ceny=(bounds[3]+bounds[2])*0.5
cenz=(bounds[5]+bounds[4])*0.5

# create a new 'Slice'
slice1 = Slice(registrationName='Slice1', Input=tensorGlyph1)
slice1.SliceType = 'Plane'
slice1.HyperTreeGridSlicer = 'Plane'
slice1.SliceOffsetValues = [0.0]

# init the 'Plane' selected for 'SliceType'
slice1.SliceType.Origin = [minx, miny, minz]

# init the 'Plane' selected for 'HyperTreeGridSlicer'
slice1.HyperTreeGridSlicer.Origin = [minx, miny, minz]

# Properties modified on slice1.SliceType
#slice1.SliceType.Normal = [0.0, 1.0, 0.0]  #XZ plane RSA
slice1.SliceType.Normal = [1.0, 0.0, 0.0]  #YZ plane RSA

# show data in view
slice1Display = Show(slice1, renderView1, 'GeometryRepresentation')

# Properties modified on slice1Display
slice1Display.LineWidth = 2.0
slice1Display.Interpolation = 'Flat'

# create a new 'Outline'
outline1 = Outline(registrationName='Outline1', Input=tensorGlyph1)

# show data in view
outline1Display = Show(outline1, renderView1, 'GeometryRepresentation')

# camera placement for renderView1
renderView1.InteractionMode = '2D'
renderView1.CameraFocalPoint = [cenx, ceny, cenz]
renderView1.CameraViewUp = [0.0, 0.0, 1.0]
renderView1.CameraParallelScale = 2.08392160457496
renderView1.Background = [0.0, 0.0, 0.0]

#renderView1.CameraPosition = [cenx, ceny-2.0*leny, cenz] #XZ plane RSA
renderView1.CameraPosition = [cenx+2.0*lenx, ceny, cenz] #YZ plane RSA

# fit all in the view
ResetCamera()

# hide data in view
Hide(tensorGlyph1, renderView1)

# toggle 3D widget visibility (only when running from the GUI)
Hide3DWidgets(proxy=slice1.SliceType)

# update the view to ensure updated data information
renderView1.Update()
