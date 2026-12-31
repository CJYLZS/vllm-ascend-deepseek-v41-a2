"""Generate basic.h/stages.h from vendored mhc910.asc (adapted from ref prepare.py).

Usage: prepare.py <mhc910.asc> <outdir>
Pure text slicing; safe on host or in container. Writes <outdir>/basic.h and
<outdir>/stages.h. Identical slicing to the A3 reference so numerics/tile
order are preserved bit-for-bit.
"""
import sys
from pathlib import Path

src_path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("mhc910.asc"))
out = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/mhc_a2_build/gen")
out.mkdir(parents=True, exist_ok=True)
source = src_path.read_text()
helpers = source[: source.index("template<bool NORMALIZE")]
helpers += "constexpr int K=4*H, MIX_K=1024, MIX_P=20, OFF=20*32;\n"
helpers += source[
    source.index("__aicore__ inline void load_cube_w") : source.index(
        "__aicore__ inline void cube_project"
    )
]
(out / "basic.h").write_text(helpers + "}\n")
stages = source[source.index("template<bool NORMALIZE") : source.index("} // namespace")]
stages += source[
    source.index("__aicore__ inline void col_norm") : source.index("template<bool CUBE=false>")
]
stages = stages.replace("GM_ADDR TMP,float eps)", "GM_ADDR TMP,float eps,int block=GetBlockIdx())")
stages = stages.replace("idx = GetBlockIdx(),", "idx = block,")
(out / "stages.h").write_text("namespace {\n" + stages + "}\n")
print(f"prepare: wrote {out/'basic.h'} and {out/'stages.h'} from {src_path}")
