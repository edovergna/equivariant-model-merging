# Pinned ZipIt! reference

The [upstream ZipIt! repository](https://github.com/gstoica27/ZipIt) is licensed
under MIT. The license notice is in [LICENSE](LICENSE).

`python scripts/setup_environment.py` installs the checkout in `.deps/ZipIt`.
The scalar baseline verifies that the checkout is clean and pinned to
`1b6ca40ba7fa6203b3bb5511d404f756d3274372`. It loads the upstream matcher
without importing the upstream training and graph runners.

The paper uses the two-source reduction `r=0.5` and the scalar matcher's
original numerical and budget rules. The architecture-specific adapter
transports the matched operators into the planar and volumetric CNNs. See
Appendix F of the report for the scalar fitting and projection protocols.
