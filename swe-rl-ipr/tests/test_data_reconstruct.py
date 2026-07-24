"""Tests for ipr.data.hf_http unified-diff reconstruction + LOC counting."""

from __future__ import annotations

import ast

from ipr.data.hf_http import _loc_from_patch, reconstruct_new_files

# A unified diff that ADDS a brand-new test file (the SWE-bench test_patch shape).
NEW_TEST_DIFF = '''\
diff --git a/tests/test_math.py b/tests/test_math.py
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/tests/test_math.py
@@ -0,0 +1,6 @@
+def test_add():
+    assert add(1, 2) == 3
+
+
+def test_zero():
+    assert add(0, 0) == 0
'''


def test_reconstruct_new_files_rebuilds_new_test_file():
    files = reconstruct_new_files(NEW_TEST_DIFF)
    assert "tests/test_math.py" in files
    body = files["tests/test_math.py"]
    # the reconstructed content is the added lines, and it parses cleanly
    assert "def test_add():" in body
    assert "assert add(1, 2) == 3" in body
    ast.parse(body)  # must be valid Python


# A patch that adds source lines AND touches a test file; only the added
# non-test source lines count toward the LOC proxy.
MIXED_PATCH = '''\
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -1,2 +1,4 @@
 def f(x):
+    y = x + 1
+    return y
--- a/tests/test_core.py
+++ b/tests/test_core.py
@@ -0,0 +1,1 @@
+def test_f(): assert f(1) == 2
'''


def test_loc_from_patch_counts_added_non_test_lines():
    loc = _loc_from_patch(MIXED_PATCH)
    # only the two added source lines (`y = x + 1`, `return y`) count;
    # the added test-file line is excluded, and `+++` headers never count.
    assert loc == 2


def test_loc_from_patch_empty():
    assert _loc_from_patch("") == 0
    assert _loc_from_patch(None) == 0
