import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

@dataclass
class Distortion:
    K1: float = 0.0
    K2: float = 0.0
    K3: float = 0.0
    P1: float = 0.0
    P2: float = 0.0

@dataclass
class PrincipalPoint:
    x: float
    y: float

@dataclass
class ImageDimensions:
    width: int
    height: int

@dataclass
class Rotation:
    M_00: float
    M_01: float
    M_02: float
    M_10: float
    M_11: float
    M_12: float
    M_20: float
    M_21: float
    M_22: float
    
    def to_matrix(self) -> np.ndarray:
        """Convert to 3x3 rotation matrix"""
        return np.array([
            [self.M_00, self.M_01, self.M_02],
            [self.M_10, self.M_11, self.M_12],
            [self.M_20, self.M_21, self.M_22]
        ])

    def to_euler(self) -> np.ndarray:
        """Convert to XYZ Euler angles (in radians)"""
        r = self.to_matrix()
        sy = np.sqrt(r[0,0] * r[0,0] + r[1,0] * r[1,0])
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2(r[2,1], r[2,2])
            y = np.arctan2(-r[2,0], sy)
            z = np.arctan2(r[1,0], r[0,0])
        else:
            x = np.arctan2(-r[1,2], r[1,1])
            y = np.arctan2(-r[2,0], sy)
            z = 0

        return np.array([x, y, z])

@dataclass
class Center:
    x: float
    y: float
    z: float
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array"""
        return np.array([self.x, self.y, self.z])

@dataclass
class Pose:
    rotation: Rotation
    center: Center
    
    def get_transform_matrix(self):
        t = np.eye(4)
        t[:3,:3] = self.rotation.to_matrix()
        t[:3,3] = self.center.to_array()
        return t

@dataclass
class Photo:
    id: int
    image_path: str
    component: int
    pose: Pose
    group: int = 0
    exif_data: Optional[dict] = None

    def get_transform_matrix(self):
        return self.pose.get_transform_matrix()

@dataclass
class Color:
    r: float = 0
    g: float = 0
    b: float = 0

@dataclass
class Measurement:
    photo_id: int = 0
    x: float = 0
    y: float = 0

@dataclass
class Position:
    x: float = 0
    y: float = 0
    z: float = 0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array"""
        return np.array([self.x, self.y, self.z])

@dataclass
class Camera:
    id: int
    pose: Pose
    intrinsics: np.ndarray
    path: str = ""

@dataclass
class TiePoint:
    id: Optional[int] = None
    color: Optional[Color] = None
    position: Optional[Position] = None
    measurements: List[Measurement] = field(default_factory=list)
    valid_matches: int = 0

@dataclass
class PhotoGroup:
    name: str
    image_dimensions: ImageDimensions
    camera_model_type: str
    camera_model_band: str
    focal_length_pixels: float
    principal_point: PrincipalPoint
    distortion: Distortion
    aspect_ratio: float
    skew: float
    photos: List[Photo]

    def get_cam_matrix(self):
        matrix = np.eye(3)

        matrix[0,0] = self.focal_length_pixels
        matrix[1,1] = self.focal_length_pixels
        matrix[0,2] = self.principal_point.x
        matrix[1,2] = self.principal_point.y

        return matrix

class MetashapeXMLParser:
    """Parser for Metashape XML files"""
    
    @staticmethod
    def parse_file(xml_path: str) -> List[PhotoGroup]:
        """Parse XML file and return list of PhotoGroups"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        photo_groups = []
        photo_count = 0
        for pg_element in root.findall('.//Photogroup'):
            photo_group = MetashapeXMLParser._parse_photogroup(pg_element)
            photo_groups.append(photo_group)
            photo_count += len(photo_group.photos)

        print(f'found {photo_count} photos in {len(photo_groups)} photo groups')

        tie_points = []
        idx = 0
        for tie_element in root.findall('.//TiePoint'):
            idx += 1
            tie_point = MetashapeXMLParser._parse_tiepoint(tie_element)
            tie_point.id = idx
            tie_points.append(tie_point)
        print(f'found {len(tie_points)} tie points')        
        return photo_groups, tie_points
    
    @staticmethod
    def _parse_photogroup(pg_element: ET.Element) -> PhotoGroup:
        """Parse a single Photogroup element"""
        
        # Parse image dimensions
        img_dim_elem = pg_element.find('ImageDimensions')
        image_dimensions = ImageDimensions(
            width=int(img_dim_elem.find('Width').text),
            height=int(img_dim_elem.find('Height').text)
        )
        
        # Parse principal point
        pp_elem = pg_element.find('PrincipalPoint')
        principal_point = PrincipalPoint(
            x=float(pp_elem.find('x').text),
            y=float(pp_elem.find('y').text)
        )
        
        # Parse distortion
        dist_elem = pg_element.find('Distortion')
        distortion = Distortion(
            K1=float(dist_elem.find('K1').text),
            K2=float(dist_elem.find('K2').text),
            K3=float(dist_elem.find('K3').text),
            P1=float(dist_elem.find('P1').text),
            P2=float(dist_elem.find('P2').text)
        )
        
        # Parse photos
        photos = []
        for photo_elem in pg_element.findall('Photo'):
            photo = MetashapeXMLParser._parse_photo(photo_elem)
            photos.append(photo)
        
        # Create PhotoGroup
        return PhotoGroup(
            name=pg_element.find('Name').text,
            image_dimensions=image_dimensions,
            camera_model_type=pg_element.find('CameraModelType').text,
            camera_model_band=pg_element.find('CameraModelBand').text,
            focal_length_pixels=float(pg_element.find('FocalLengthPixels').text),
            principal_point=principal_point,
            distortion=distortion,
            aspect_ratio=float(pg_element.find('AspectRatio').text),
            skew=float(pg_element.find('Skew').text),
            photos=photos
        )
    
    @staticmethod
    def _parse_photo(photo_elem: ET.Element) -> Photo:
        """Parse a single Photo element"""
        
        # Parse pose
        pose_elem = photo_elem.find('Pose')
        
        # Parse rotation matrix
        rot_elem = pose_elem.find('Rotation')
        rotation = Rotation(
            M_00=float(rot_elem.find('M_00').text),
            M_01=float(rot_elem.find('M_01').text),
            M_02=float(rot_elem.find('M_02').text),
            M_10=float(rot_elem.find('M_10').text),
            M_11=float(rot_elem.find('M_11').text),
            M_12=float(rot_elem.find('M_12').text),
            M_20=float(rot_elem.find('M_20').text),
            M_21=float(rot_elem.find('M_21').text),
            M_22=float(rot_elem.find('M_22').text)
        )
        
        # Parse center
        center_elem = pose_elem.find('Center')
        center = Center(
            x=float(center_elem.find('x').text),
            y=float(center_elem.find('y').text),
            z=float(center_elem.find('z').text)
        )
        
        pose = Pose(rotation=rotation, center=center)
        
        return Photo(
            id=int(photo_elem.find('Id').text),
            image_path=photo_elem.find('ImagePath').text,
            component=int(photo_elem.find('Component').text),
            pose=pose
        )

    @staticmethod
    def _parse_tiepoint(tie_element: ET.Element) -> TiePoint:

      # --- 3D position ---
        pos_elem = tie_element.find("Position")
        if pos_elem is not None:
            pose = Position(
                x =float(pos_elem.findtext("x")),
                y =float(pos_elem.findtext("y")),
                z =float(pos_elem.findtext("z"))
            )
        else:
            pose = None

        # --- Color ---
        color_elem = tie_element.find("Color")
        if color_elem is not None:
            color = Color(
                r = float(color_elem.findtext("Red")),
                g = float(color_elem.findtext("Green")),
                b = float(color_elem.findtext("Blue"))
            )
        else:
            color = None

        # --- Measurements ---
        measurements = []
        for m in tie_element.findall("Measurement"):
            photo_id = int(m.findtext("PhotoId"))
            x = float(m.findtext("x"))
            y = float(m.findtext("y"))
            measurements.append(
                Measurement(
                    photo_id = photo_id,
                    x = x,
                    y = y
                )
            )

        return TiePoint(
            position=pose,
            color=color,
            measurements=measurements,
            valid_matches = len(measurements)
        )
