"""Same G8 panel on Pro and PPU with dual stops and thinking disabled."""
from pathlib import Path
import sys
from aligned_pair import Native, Aligned, panel

root, base, mode = sys.argv[1:]
panel.Projection = {'native':Native, 'rounded':Aligned, 'qdq':panel.Projection}[mode]
panel.main(Path(root), base, 'D', 450, mode, 16)
