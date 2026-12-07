# Dump evir's datasets exactly as R sees them, for cross-checking the CSVs.
# Values are written in C99 hex-float notation ("%a"), which is bit-exact.
#   Rscript tests/reference/dump_datasets.R tests/reference/datasets
library(evir)
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "datasets"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
for (nm in c("bmw", "danish", "nidd.annual", "nidd.thresh", "siemens",
             "sp.raw", "spto87")) {
  e <- new.env()
  data(list = nm, package = "evir", envir = e)
  x <- get(nm, envir = e)
  tm <- attributes(x)$times
  df <- data.frame(value = sprintf("%a", as.numeric(x)))
  if (!is.null(tm)) df$date <- format(as.POSIXct(tm), "%Y-%m-%d", tz = "UTC")
  write.csv(df, file.path(out, paste0(nm, ".csv")), row.names = FALSE)
}
cat("R", R.version.string, "evir", as.character(packageVersion("evir")), "\n",
    file = file.path(out, "VERSION"))
