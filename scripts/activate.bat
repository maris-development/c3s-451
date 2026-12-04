@echo off
REM Point R at the copy inside this environment, not at a CRAN install.
set "R_HOME=%CONDA_PREFIX%\lib\R"
set "R_LIBS_USER=%CONDA_PREFIX%\lib\R\library"
