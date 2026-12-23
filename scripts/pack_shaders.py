"""
Embeds the compiled shaders in the binary: for each variant listed by
scripts/build_shaders.py, writes its SPIR-V as a uint32_t array plus one index
row per dtype it serves.

Each variant's layout (its specialization constants and push constants, from
the -reflection-json slangc writes beside the .spv) goes in SHADER_LAYOUTS, which
the shader manager checks every dispatch's builders against.

Output, in the build directory, included by the shader manager and the autotuner:

    shader_registry.h     declares SHADER_BINARIES and SHADER_INDEX
    shader_registry.cpp   defines them:

        static const uint32_t spv_binary_f32[] = { 0x07230203, ... };

        const ShaderBinary SHADER_BINARIES[] = {
            { "binary_f32", spv_binary_f32, sizeof(spv_binary_f32), 0x9f2c...ull },
        };

        const ShaderIndexEntry SHADER_INDEX[] = {
            { Kernel::BINARY, c10::ScalarType::Float, DtypeMode::NATIVE, c10::ScalarType::Undefined, DtypeMode::NATIVE, 0 },
        };

    shader_structs.h      one Spec and one Push struct per kernel, which ops fill
                          in by name (see "Kernel structs" below)

The arrays live in their own translation unit, so editing shader.cpp doesn't
recompile tens of megabytes of SPIR-V.
"""

import argparse
import hashlib
import itertools
import json
import struct
from pathlib import Path

from config import SPEC_GROUPS, SpecGroup


def spv_to_c_array(spv_file: Path, array_name: str) -> tuple[str, int]:
    """Reads a .spv binary and formats it as a C++ uint32_t array definition, plus a 64-bit hash of its contents."""
    binary_data = spv_file.read_bytes()

    # pad to a multiple of 4 bytes
    if len(binary_data) % 4 != 0:
        binary_data += b'\x00' * (4 - (len(binary_data) % 4))

    words = struct.unpack(f'<{len(binary_data) // 4}I', binary_data)
    lines = []
    for i in range(0, len(words), 16):
        lines.append(','.join(f'0x{word:08x}' for word in words[i:i + 16]))
    body = ',\n'.join(lines)
    digest = int.from_bytes(hashlib.blake2b(binary_data, digest_size=8).digest(), 'little')
    return f'static const uint32_t {array_name}[] = {{\n{body}\n}};\n', digest


SCALAR_BYTES = {'int8': 1, 'uint8': 1, 'int16': 2, 'uint16': 2, 'float16': 2, 'int32': 4, 'uint32': 4, 'float32': 4,
                'int64': 8, 'uint64': 8, 'float64': 8}


def read_layout(path: Path) -> tuple[tuple, tuple]:
    """
    A variant's specialization constants as (name, constant_id, bytes) and its push constants as (name, offset, bytes),
    from slangc's reflection. A struct or array member is one field, checked whole.
    """
    reflection = json.loads(path.read_text())
    spec = []
    for parameter in reflection.get('parameters', []):
        binding = parameter['binding']
        if binding['kind'] != 'specializationConstant':
            raise ValueError(f'{path}: {parameter["name"]} is a {binding["kind"]}; kernels take only push constants')
        scalar = parameter['type'].get('scalarType')
        if scalar not in SCALAR_BYTES:
            raise ValueError(f'{path}: specialization constant {parameter["name"]} has unsupported type {parameter["type"]}')
        spec.append((parameter['name'], binding['index'], SCALAR_BYTES[scalar]))

    (entry,) = reflection['entryPoints']
    if any(p.get('semanticName') == 'SV_DISPATCHTHREADID' for p in entry.get('parameters', [])):
        raise ValueError(f'{path}: {entry["name"]} takes SV_DispatchThreadID, which is wrong in a sliced dispatch on MoltenVK; '
                         'use dispatch_thread() from core/indexing.slang')
    blocks = [p for p in entry.get('parameters', []) if p.get('binding', {}).get('kind') == 'uniform']
    if len(blocks) > 1:
        raise ValueError(f'{path}: {entry["name"]} takes {len(blocks)} uniform parameters; put them in one push constant struct')
    push = []
    for block in blocks:
        for field in block['type']['fields']:
            push.append((field['name'], field['binding']['offset'], field['binding']['size']))
    return tuple(sorted(spec, key=lambda c: c[1])), tuple(push)


def layout_array(name: str, fields: tuple) -> str:
    rows = ', '.join(f'{{ "{n}", {a}, {b} }}' for n, a, b in fields)
    return f'static const ShaderLayoutField {name}[] = {{ {rows} }};\n'


def used_spec_constants(spv_file: Path) -> set[int]:
    """The constant_ids of the specialization constants a SPIR-V module keeps: one the entry point never reads is dropped."""
    data = spv_file.read_bytes()
    words = struct.unpack(f'<{len(data) // 4}I', data)
    used = set()
    i = 5
    while i < len(words):
        count, opcode = words[i] >> 16, words[i] & 0xffff
        if opcode == 71 and words[i + 2] == 1:  # OpDecorate <id> SpecId <n>
            used.add(words[i + 3])
        i += count
    return used


# a kernel's Spec and Push structs: every member is Required<T>, so leaving one out doesn't compile

CPP_SCALARS = {'uint32': 'uint32_t', 'int32': 'int32_t', 'uint64': 'uint64_t', 'int64': 'int64_t', 'float32': 'float',
               'float64': 'double'}


def camel(name: str) -> str:
    return ''.join(part.capitalize() for part in name.split('_'))


def field_type(field: dict, where: str) -> str:
    """The C++ type of a push constant member, as one variant declares it."""
    t = field['type']
    if t['kind'] == 'scalar':
        return CPP_SCALARS[t['scalarType']]
    if t['kind'] == 'array' and t['elementType']['kind'] == 'scalar':
        return f'std::array<{CPP_SCALARS[t["elementType"]["scalarType"]]}, {t["elementCount"]}>'
    if t['kind'] == 'struct':
        members = {m['type'].get('scalarType') for m in t['fields']}
        if len(members) == 1 and None not in members:
            return f'std::array<{CPP_SCALARS[members.pop()]}, {len(t["fields"])}>'
    raise ValueError(f'{where}: unsupported push constant type {json.dumps(t)}')


def spec_group_struct(group: SpecGroup) -> str:
    return '\n'.join([f'struct {group.name} {{'] + [f'    Required<uint32_t> {n};' for n in group.constants] + ['};\n'])


def kernel_struct(kernel: str, layouts: list[tuple[str, dict, set]]) -> tuple[str, tuple]:
    """
    The Spec and Push structs of one kernel, from every variant's (name, reflection, used constant ids); also a
    signature two kernels share only when their structs are the same.
    """
    spec, push, used = None, None, set()
    for name, reflection, variant_used in layouts:
        constants = sorted(((p['name'], p['binding']['index']) for p in reflection['parameters']), key=lambda c: c[1])
        if spec is None:
            spec = constants
        elif spec != constants:
            raise ValueError(f'{name}: its specialization constants differ from another {kernel} variant\'s')
        used |= variant_used

        (entry,) = reflection['entryPoints']
        blocks = [p for p in entry.get('parameters', []) if p.get('binding', {}).get('kind') == 'uniform']
        fields = [(f['name'], field_type(f, f'{name}.{f["name"]}')) for b in blocks for f in b['type']['fields']]
        if push is None:
            push = fields
            continue
        if [f for f, _ in fields] != [f for f, _ in push]:
            raise ValueError(f'{name}: its push constants differ from another {kernel} variant\'s')
        push = [(f, t if t == other else 'PushScalar') for (f, t), (_, other) in zip(push, fields)]

    declared = {n for n, _ in spec}
    groups = [g for g in SPEC_GROUPS if declared.issuperset(g.constants)]
    member_of = {n: f'{g.member}.{n}' for g in groups for n in g.constants}
    spec = [(n, i) for n, i in spec if i in used]
    single = [n for n, _ in spec if n not in member_of]

    for f, t in push:
        if t == 'PushScalar' or f != 'metadata':
            continue
        if t != 'uint64_t':
            raise ValueError(f'{kernel}: metadata must be a uint64_t address')
    push = [(f, 'const Metadata*' if f == 'metadata' else t) for f, t in push]

    lines = [f'struct {camel(kernel)} {{', '    struct Spec {']
    lines += [f'        {g.name} {g.member};' for g in groups]
    lines += [f'        Required<uint32_t> {n};' for n in single]
    lines.append(f'        template <typename F> void visit(F&&{" f" if spec else ""}) const {{')
    lines += [f'            f("{n}", {i}u, {member_of.get(n, n)}.value);' for n, i in spec]
    lines += ['        }', '    };', '    struct Push {']
    lines += [f'        Required<{t}> {n}' + (f' = {t}{{}};' if n == 'padding' else ';') for n, t in push]
    lines.append(f'        template <typename F> void visit(F&&{" f" if push else ""}) const {{')
    lines += [f'            f("{n}", {n}.value);' for n, _ in push]
    lines += ['        }', '    };', '};\n']
    return '\n'.join(lines), (tuple(g.name for g in groups), tuple(spec), tuple(push))


STRUCTS_HEADER = '''// --- AUTO-GENERATED BY scripts/pack_shaders.py --- //
// Do not edit manually: a kernel's structs follow its shader's specialization and push constants.

#pragma once
#include <array>
#include <cstdint>
#include "vulkan/kernel_args.h"

namespace torchvulkan::kernels {

'''


def index_rows(variant: dict, binary: int) -> list[str]:
    """
    One SHADER_INDEX row per aten dtype combination the variant serves - a u8
    variant serves both Byte and Bool, and a copy width serves every dtype of
    that size.
    """
    kernel = f'Kernel::{variant["kernel"].upper()}'
    rows = []
    modes = [f'DtypeMode::{mode.upper()}' for _, mode in variant['aten']] + ['DtypeMode::NATIVE']

    for combo in itertools.product(*(aten for aten, _ in variant['aten'])):
        dtype = f'c10::ScalarType::{combo[0]}'
        dtype2 = f'c10::ScalarType::{combo[1]}' if len(combo) > 1 else 'c10::ScalarType::Undefined'
        rows.append(f'    {{ {kernel}, {dtype}, {modes[0]}, {dtype2}, {modes[1]}, {binary} }}, // {variant["name"]}')

    return rows


def write_if_changed(path: Path, text: str):
    """Leaves the file untouched when nothing changed, so its dependents do not rebuild."""
    if path.exists() and path.read_text() == text:
        return
    path.write_text(text)


HEADER = '''// --- AUTO-GENERATED BY scripts/pack_shaders.py --- //
// Do not edit manually!

#pragma once
#include <c10/core/ScalarType.h>
#include <cstddef>
#include <cstdint>
#include "shader_kernels.h"

namespace torchvulkan {

struct ShaderBinary {
    const char* name;
    const uint32_t* code;
    size_t size;
    uint64_t hash;
};

struct ShaderIndexEntry {
    Kernel kernel;
    c10::ScalarType dtype;
    DtypeMode mode;
    c10::ScalarType dtype2;
    DtypeMode mode2;
    uint32_t binary;
};

// a specialization constant (offset = its constant_id) or a push constant member, as the shader declares it
struct ShaderLayoutField {
    const char* name;
    uint32_t offset;
    uint32_t size;
};

struct ShaderLayout {
    const ShaderLayoutField* spec;
    uint32_t num_spec;
    const ShaderLayoutField* push;
    uint32_t num_push;
};

extern const ShaderBinary SHADER_BINARIES[];
extern const ShaderLayout SHADER_LAYOUTS[]; // one per binary
extern const size_t NUM_SHADER_BINARIES;
extern const ShaderIndexEntry SHADER_INDEX[];
extern const size_t NUM_SHADER_INDEX;

} // namespace torchvulkan
'''


def main(args):
    variants = json.loads(args.variants.read_text())

    arrays = []
    binaries = []
    index = []
    layouts = []
    layout_arrays = {}  # fields -> array name: variants of one entry point share theirs

    def layout_ref(fields: tuple) -> str:
        if not fields:
            return 'nullptr, 0'
        if fields not in layout_arrays:
            layout_arrays[fields] = f'layout_{len(layout_arrays)}'
            arrays.append(layout_array(layout_arrays[fields], fields))
        return f'{layout_arrays[fields]}, {len(fields)}'

    by_kernel = {}  # kernel -> [(variant, reflection, used constant ids)]

    for binary, variant in enumerate(variants):
        array_name = f'spv_{variant["name"]}'
        array, digest = spv_to_c_array(args.build / f'{variant["name"]}.spv', array_name)
        arrays.append(array)
        binaries.append(f'    {{ "{variant["name"]}", {array_name}, sizeof({array_name}), 0x{digest:016x}ull }},')
        index.extend(index_rows(variant, binary))
        spec, push = read_layout(args.build / f'{variant["name"]}.json')
        by_kernel.setdefault(variant['kernel'], []).append(
            (variant['name'], json.loads((args.build / f'{variant["name"]}.json').read_text()), used_spec_constants(args.build / f'{variant["name"]}.spv')))
        layouts.append(f'    {{ {layout_ref(spec)}, {layout_ref(push)} }}, // {variant["name"]}')

    source = [
        '// --- AUTO-GENERATED BY scripts/pack_shaders.py --- //',
        '// Do not edit manually!\n',
        f'#include "{args.header.name}"\n',
        'namespace torchvulkan {\n',
    ]
    source.extend(arrays)
    source.append('const ShaderBinary SHADER_BINARIES[] = {')
    source.extend(binaries)
    source.append('};\n')
    source.append('const size_t NUM_SHADER_BINARIES = sizeof(SHADER_BINARIES) / sizeof(SHADER_BINARIES[0]);\n')
    source.append('const ShaderLayout SHADER_LAYOUTS[] = {')
    source.extend(layouts)
    source.append('};\n')
    source.append('const ShaderIndexEntry SHADER_INDEX[] = {')
    source.extend(index)
    source.append('};\n')
    source.append('const size_t NUM_SHADER_INDEX = sizeof(SHADER_INDEX) / sizeof(SHADER_INDEX[0]);\n')
    source.append('} // namespace torchvulkan\n')

    structs = [STRUCTS_HEADER] + [spec_group_struct(g) for g in SPEC_GROUPS]
    shared = {}  # signature -> the first kernel with those structs: kernels that share an entry point's layout share its type
    for kernel, layouts in by_kernel.items():
        text, signature = kernel_struct(kernel, layouts)
        if signature in shared:
            structs.append(f'using {camel(kernel)} = {camel(shared[signature])};\n')
            continue
        shared[signature] = kernel
        structs.append(text)
    structs.append('} // namespace torchvulkan::kernels\n')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_if_changed(args.structs, '\n'.join(structs))
    write_if_changed(args.header, HEADER)
    args.out.write_text('\n'.join(source))
    print(f'Packed {len(variants)} shaders into {args.out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pack compiled Vulkan shaders into a C++ source file.')
    parser.add_argument('--build', type=Path, default=Path('build/shaders'), help='Directory containing compiled .spv files')
    parser.add_argument('--variants', type=Path, default=Path('build/shaders/variants.json'), help='Variant list written by build_shaders.py')
    parser.add_argument('--out', type=Path, default=Path('build/generated/shader_registry.cpp'), help='Output source file path')
    parser.add_argument('--header', type=Path, default=Path('build/generated/shader_registry.h'), help='Output header file path')
    parser.add_argument('--structs', type=Path, default=Path('build/generated/shader_structs.h'), help='Output kernel struct header path')
    main(parser.parse_args())
