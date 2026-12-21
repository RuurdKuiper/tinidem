"""
Base class and data structures for DEM data sources.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path

import numpy as np


@dataclass
class DataSourceResult:
    """Result from a data source fetch operation."""
    
    # The elevation data
    height_map: np.ndarray
    
    # Resolution in meters per pixel
    resolution: float
    
    # Source name
    source: str
    
    # Coordinate reference system
    crs: str = "EPSG:4326"
    
    # Bounding box in native CRS (min_x, min_y, max_x, max_y)
    bounds: Optional[Tuple[float, float, float, float]] = None
    
    # NoData value used in the heightmap
    nodata_value: float = -9999
    
    # Pixel size (x, y) in meters for proper aspect ratio
    pixel_size: Optional[Tuple[float, float]] = None
    
    # Files used to create this result
    source_files: List[str] = field(default_factory=list)
    
    # Any warnings or notes
    messages: List[str] = field(default_factory=list)
    
    # Merge components for debugging/visualization (primary, fallback, mask)
    merge_components: Optional[dict] = None

    # Row orientation of height_map (see ORIENTATION below):
    #   True  -> row 0 = north (GeoTIFF convention; world-pipeline high-res sources)
    #   False -> row 0 = south (model / STL convention; global input DEMs)
    #   None  -> unknown (legacy); oriented() refuses to guess
    north_up: Optional[bool] = None

    def oriented(self, north_up: bool) -> np.ndarray:
        """Return height_map with the requested row orientation.

        ORIENTATION: every source returns an EPSG:4326 lat/lon box centred on the
        request (half-size radius_m at 111,320 m/deg), but two row orders exist
        in this codebase: the super-resolution model, the imagery fetchers and
        the STL/mesh code use row 0 = south; the world pipeline and GeoTIFF
        output use row 0 = north. Always convert through this method instead of
        assuming one.
        """
        if self.north_up is None:
            raise ValueError(
                f"{self.source}: row orientation unknown; set DataSourceResult.north_up"
            )
        if self.north_up == north_up:
            return self.height_map
        return np.flipud(self.height_map)

    def __str__(self) -> str:
        rows, cols = self.height_map.shape
        return (
            f"DataSourceResult from {self.source}:\n"
            f"  Size: {rows} x {cols} pixels\n"
            f"  Resolution: {self.resolution:.2f}m/px\n"
            f"  Elevation range: {self.height_map.min():.1f}m - {self.height_map.max():.1f}m\n"
            f"  CRS: {self.crs}"
        )


@dataclass
class DownloadRequirement:
    """Information about required file download."""
    
    filename: str
    url: str
    description: str
    size_estimate: Optional[str] = None
    instructions: Optional[str] = None


class DataSource(ABC):
    """Abstract base class for terrain data sources."""
    
    # Human-readable name
    name: str = "Unknown"
    
    # Approximate resolution in meters
    resolution: float = 30.0
    
    # Supported regions (empty = global)
    regions: List[str] = []
    
    @abstractmethod
    def is_available(
        self,
        lat: float,
        lon: float,
        radius_m: float
    ) -> bool:
        """
        Check if this data source can provide data for the given location.
        
        Args:
            lat: Center latitude in WGS84
            lon: Center longitude in WGS84
            radius_m: Radius in meters
        
        Returns:
            True if data is available (or can be downloaded)
        """
        pass
    
    @abstractmethod
    def fetch(
        self,
        lat: float,
        lon: float,
        radius_m: float,
        **kwargs
    ) -> DataSourceResult:
        """
        Fetch elevation data for the given location.
        
        Args:
            lat: Center latitude in WGS84
            lon: Center longitude in WGS84
            radius_m: Radius in meters
            **kwargs: Source-specific options
        
        Returns:
            DataSourceResult with elevation data
        
        Raises:
            FileNotFoundError: If required files are missing
            ValueError: If parameters are invalid
            RuntimeError: If fetch operation fails
        """
        pass
    
    def get_download_requirements(
        self,
        lat: float,
        lon: float,
        radius_m: float
    ) -> List[DownloadRequirement]:
        """
        Get list of files that need to be downloaded for this location.
        
        Override in subclasses that support local file sources.
        
        Returns:
            List of DownloadRequirement objects (empty if no downloads needed)
        """
        return []
    
    def get_expected_resolution(
        self,
        lat: float,
        lon: float
    ) -> float:
        """
        Get the expected resolution for a given location.
        
        Some sources have varying resolution by region.
        
        Returns:
            Resolution in meters per pixel
        """
        return self.resolution
    
    def supports_region(self, region: str) -> bool:
        """Check if this source supports a given region."""
        if not self.regions:
            return True  # Global source
        return region.lower() in [r.lower() for r in self.regions]
    
    def __str__(self) -> str:
        return f"{self.name} (~{self.resolution}m resolution)"


class LocalFileSource(DataSource):
    """Base class for sources that use local files."""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize with optional custom data directory.
        
        Args:
            data_dir: Path to local data files. If None, uses config default.
        """
        self.data_dir = Path(data_dir) if data_dir else None
    
    def _get_data_dir(self) -> Path:
        """Get the data directory, falling back to config default."""
        if self.data_dir:
            return self.data_dir
        
        from ..config import get_config
        config = get_config()
        paths = config.get("paths", {}).get("local_data", {})
        
        # Subclasses should override this with their specific path key
        return Path(paths.get("default", "./data"))
    
    def _find_files(self, pattern: str) -> List[Path]:
        """Find files matching a pattern in the data directory."""
        data_dir = self._get_data_dir()
        if not data_dir.exists():
            return []
        return list(data_dir.glob(pattern))
