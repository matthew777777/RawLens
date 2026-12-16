# SPDX-License-Identifier: GPL-3.0-or-later
"""Embed a green prepass compiled by the pinned NDK; called by CMake.
Usage: embed_spirv.py in.spv out.h [symbol]  (symbol defaults to kMhcGreenSpv)."""
import struct,sys
from pathlib import Path
source,output=map(Path,sys.argv[1:3])
symbol=sys.argv[3] if len(sys.argv)>3 else 'kMhcGreenSpv'
data=source.read_bytes();assert len(data)%4==0 and data[:4]==bytes.fromhex('03022307')
words=struct.unpack('<'+'I'*(len(data)//4),data)
text='// Generated from '+source.stem+'.comp; do not edit.\n#pragma once\n#include <cstdint>\nstatic constexpr uint32_t '+symbol+'[] = {\n'
text+='\n'.join('    '+','.join('0x%08xu'%w for w in words[i:i+8])+',' for i in range(0,len(words),8))
output.write_text(text+'\n};\n')
