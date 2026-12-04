# Install the pinned rwwa version into the project R library.
# The library lives inside the pixi environment, so each user has a private copy.

RWWA_COMMIT <- "6e2132199bd78b7ca7ef7e58e4bed638d2a46eb5"

lib <- .libPaths()[1]
cat("R library:", lib, "\n")

lock <- file.path(lib, "00LOCK-rwwa")
if (dir.exists(lock)) {
  cat("Removed a stale lock from an interrupted install.\n")
  unlink(lock, recursive = TRUE, force = TRUE)
}

installed_sha <- tryCatch(
  packageDescription("rwwa", fields = "RemoteSha"),
  error = function(e) NA
)

if (identical(installed_sha, RWWA_COMMIT)) {
  cat("rwwa is already at the pinned commit. Nothing to do.\n")
} else {
  cat("Install rwwa at commit", RWWA_COMMIT, "\n")
  remotes::install_github(
    paste0("WorldWeatherAttribution/rwwa@", RWWA_COMMIT),
    upgrade = "never",
    INSTALL_opts = "--no-lock"
  )
}

library(rwwa)
cat("rwwa version:", as.character(packageVersion("rwwa")), "\n")
cat("rwwa commit :", packageDescription("rwwa", fields = "RemoteSha"), "\n")
