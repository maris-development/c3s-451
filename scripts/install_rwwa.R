# Install rwwa into the R library of this environment, from the source archive.
#
# The library installs the same commit with remotes::install_github, which
# reads api.github.com. That call fails on a laptop behind a proxy and on a
# build server, with a token and without one. A plain archive download has no
# such step.
#
# The commit is written into the package metadata, the way install_github
# records it. Utils.install_r_packages() then finds the pinned commit and does
# nothing, so the notebooks keep working unchanged.

RWWA_SHA <- "6e2132199bd78b7ca7ef7e58e4bed638d2a46eb5"
RWWA_URL <- paste0(
  "https://github.com/maris-development/rwwa/archive/", RWWA_SHA, ".tar.gz"
)

lib <- .libPaths()[1]
message("R library: ", lib)

# The commit of the installed rwwa, or an empty string
installed_sha <- function() {
  value <- tryCatch(
    suppressWarnings(packageDescription("rwwa")$RemoteSha),
    error = function(e) NULL
  )
  if (is.null(value) || length(value) != 1 || is.na(value)) "" else value
}

# Record the commit where packageDescription reads it
stamp_commit <- function(sha) {
  meta_file <- file.path(lib, "rwwa", "Meta", "package.rds")
  meta <- readRDS(meta_file)
  meta$DESCRIPTION["RemoteSha"] <- sha
  saveRDS(meta, meta_file)
}

if (identical(installed_sha(), RWWA_SHA)) {
  message("rwwa is already at the pinned commit. Nothing to do.")
} else {
  # Remove a lock only when no install can still be using it
  lock <- file.path(lib, "00LOCK-rwwa")
  if (dir.exists(lock)) {
    age <- difftime(Sys.time(), file.info(lock)$mtime, units = "mins")
    if (age > 10) {
      message("Removed a lock from an install that stopped.")
      unlink(lock, recursive = TRUE, force = TRUE)
    }
  }
  message("Install rwwa from ", RWWA_URL)
  remotes::install_url(
    RWWA_URL,
    upgrade = "never",
    dependencies = FALSE,
    INSTALL_opts = "--no-lock"
  )
  stamp_commit(RWWA_SHA)
}

suppressMessages(library(rwwa))
message("rwwa version: ", as.character(packageVersion("rwwa")))
message("rwwa commit : ", installed_sha())
