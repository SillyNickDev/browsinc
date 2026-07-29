"""
BrowSync version — single source of truth.

The version string was previously written out by hand in four places (the
csproj, module.json, the donation client's User-Agent, and the ONNX metadata)
and had already drifted: the C# module logged v0.3.0 while the project was on
0.2.x. Anything in Python that needs the version imports it from here.

The two C# files still carry their own copy because MSBuild cannot import a
Python module; .github/workflows/ci.yml checks that they agree.
"""

BROWSYNC_VERSION = "0.3.0"
BROWSYNC_CODENAME = "Observant Orm"
