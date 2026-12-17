# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Compiler diagnostics for accidentally serialized parallel loops."""

from tensor.compiler.serialization import inspect_text, warn_serialized_loops


# DSPARK-EXPERIMENTAL
def test_serial_loop_with_loop_indexed_output_is_reported():
    source = '''
import tilelang.language as T

def kernel(x, out):
    with T.Kernel(1, threads=1):
        for row in range(4):
            for column in T.unroll(8):
                out[row, column] = x[row, column]
'''
    findings = inspect_text(source)
    assert len(findings) == 1
    assert findings[0].loop_variable == "row"
    assert findings[0].extent == 4
    assert findings[0].buffers == ("out",)


# DSPARK-EXPERIMENTAL
def test_serial_reduction_is_not_reported():
    source = '''
import tilelang.language as T

def kernel(x, out):
    with T.Kernel(1, threads=1):
        for tile in T.serial(8):
            out[0] += x[tile]
'''
    assert inspect_text(source) == []


# DSPARK-EXPERIMENTAL
def test_buffer_store_loop_is_reported():
    source = '''
import tilelang.language as T

def kernel(acc, x):
    with T.Kernel(1, threads=1):
        for row in range(4):
            T.buffer_store(acc, x[row, 0], [row, 0])
'''
    findings = inspect_text(source)
    assert len(findings) == 1
    assert findings[0].buffers == ("acc",)


# DSPARK-EXPERIMENTAL
def test_opt_in_warning_reads_kernel_source(tmp_path, monkeypatch):
    path = tmp_path / "kernel.py"
    path.write_text(
        '''
import tilelang.language as T

def kernel(x, out):
    with T.Kernel(1, threads=1):
        for row in range(4):
            out[row, 0] = x[row, 0]
'''
    )
    monkeypatch.setenv("TENSOR_SERIALIZATION_WARNINGS", "1")
    findings = warn_serialized_loops(path)
    assert len(findings) == 1
    assert findings[0].loop_variable == "row"
