# Install the pinned rwwa version into the project R library.
# The library lives inside the pixi environment, so each user has a private copy.
#
# The install reads the source archive straight from GitHub. It does not use
# the GitHub API, so it needs no token. remotes::install_github() uses the API
# with a shared token that is rate limited, and it fails with "Bad credentials".

RWWA_COMMIT <- "6e2132199bd78b7ca7ef7e58e4bed638d2a46eb5"
RWWA_URL <- paste0(
  "https://github.com/WorldWeatherAttribution/rwwa/archive/",
  RWWA_COMMIT, ".tar.gz"
)

# Report the commit of the installed rwwa, or NA.
installed_commit <- function() {
  field <- function(name) {
    value <- tryCatch(packageDescription("rwwa", fields = name),
                      error = function(e) NA)
    if (length(value) != 1 || is.na(value)) NA else value
  }
  sha <- field("RemoteSha")
  if (!is.na(sha)) return(sha)
  url <- field("RemoteUrl")
  if (!is.na(url)) return(sub("[.]tar[.]gz$", "", basename(url)))
  NA
}

lib <- .libPaths()[1]
cat("R library:", lib, "\n")

lock <- file.path(lib, "00LOCK-rwwa")
if (dir.exists(lock)) {
  cat("Removed a stale lock from an interrupted install.\n")
  unlink(lock, recursive = TRUE, force = TRUE)
}

if (identical(suppressWarnings(installed_commit()), RWWA_COMMIT)) {
  cat("rwwa is already at the pinned commit. Nothing to do.\n")
} else {
  cat("Install rwwa from", RWWA_URL, "\n")
  # dependencies = FALSE: conda supplies every package rwwa needs. Without
  # this, remotes tries to build suggested packages from source, which fails
  # on a machine with no compiler. The library() call below proves the
  # install is complete.
  remotes::install_url(RWWA_URL, upgrade = "never", dependencies = FALSE,
                       INSTALL_opts = "--no-lock")
}

suppressMessages(library(rwwa))
cat("rwwa version:", as.character(packageVersion("rwwa")), "\n")
cat("rwwa commit :", installed_commit(), "\n")
