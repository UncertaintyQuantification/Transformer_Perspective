# OpenWebText cut to 30 MB / 10 MB / 10 MB of text, GPT-2 BPE tokens, batches and
# independent random streams on R's Mersenne-Twister generator.
# Source after init_openwebtext.R.
#
# Source: the official OpenWebText corpus (Skylion007/openwebtext on the Hugging Face hub,
# the dataset that nanoGPT's data/openwebtext/prepare.py loads), in its parquet export of
# 80 files of about 300 MB. openwebtext_prepare() builds the benchmark once:
#   1. downloads the GPT-2 BPE files encoder.json and vocab.bpe from the URLs that tiktoken
#      uses and checks their SHA-256 against tiktoken's expected hashes,
#   2. downloads the first parquet file (about 100,000 documents) into raw/,
#   3. shuffles its documents with a fixed seed and fills the training, validation and test
#      sets in this order, each until it holds at least its number of UTF-8 bytes
#      (30, 10 and 10 MB by default, 1 MB = 10^6 bytes), so the sets share no document,
#   4. tokenizes every document as nanoGPT does, enc.encode_ordinary(text) followed by the
#      end-of-text token 50256, with gpt2_bpe_core.h (a C++ port of tiktoken's "gpt2"
#      encoding, 50,257 tokens), and writes train.bin, val.bin and test.bin (token ids as
#      uint16, the format of nanoGPT), meta.json and documents.csv.
# The result does not depend on the machine: the document order comes from the seeded
# stream and the tokenizer reproduces tiktoken exactly.
OPENWEBTEXT_SOURCE <- list(
  label = "OpenWebText",
  dataset = "Skylion007/openwebtext",
  parquet_api = "https://datasets-server.huggingface.co/parquet?dataset=Skylion007/openwebtext",
  parquet_base = "https://huggingface.co/datasets/Skylion007/openwebtext/resolve/refs%2Fconvert%2Fparquet/plain_text/train/",
  bpe_base = "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/",
  bpe_sha256 = c(encoder.json = "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
                 vocab.bpe = "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
  vocab_size = 50257L, eot = 50256L)
OPENWEBTEXT_SPLITS <- c("train", "val", "test")

openwebtext_folder <- function(data_root) file.path(path.expand(data_root), "openwebtext")

openwebtext_download_file <- function(url, path, what) {
  if (file.exists(path) && file.info(path)$size > 0) return(invisible(path))
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  message("Downloading ", what, " ...")
  old <- options(timeout = max(3600, getOption("timeout")))
  on.exit(options(old), add = TRUE)
  part <- paste0(path, ".part")
  status <- tryCatch(utils::download.file(url, part, mode = "wb", quiet = TRUE), error = function(e) {
    unlink(part)
    stop("Download failed for ", what, ": ", conditionMessage(e), "\nDownload ", url, " manually into ", path,
         call. = FALSE)
  })
  if (status != 0) { unlink(part); stop("Download failed for ", what) }
  file.rename(part, path)
  invisible(path)
}

# GPT-2 byte-level BPE: bytes_to_unicode() of the GPT-2 encoder maps every byte to a printable
# character; its inverse turns the keys of encoder.json back into byte strings.
openwebtext_byte_decoder <- function() {
  bs <- c(33:126, 161:172, 174:255)
  cs <- bs
  n <- 0L
  for (b in 0:255) if (!(b %in% bs)) { bs <- c(bs, b); cs <- c(cs, 256L + n); n <- n + 1L }
  dec <- integer(max(cs) + 1L)
  dec[cs + 1L] <- bs
  dec
}
# Byte strings of the 50,257 tokens (list element id + 1 holds token id), from encoder.json.
openwebtext_token_bytes <- function(folder) {
  path <- file.path(folder, "gpt2", "encoder.json")
  enc <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  ids <- vapply(enc, as.integer, 0L)
  dec <- openwebtext_byte_decoder()
  out <- vector("list", length(ids))
  keys <- names(enc)
  for (k in seq_along(ids)) out[[ids[k] + 1L]] <- as.raw(dec[utf8ToInt(keys[k]) + 1L])
  if (length(out) != OPENWEBTEXT_SOURCE$vocab_size) stop("encoder.json does not hold 50,257 tokens")
  out
}
openwebtext_bpe_files <- function(folder) {
  for (file in names(OPENWEBTEXT_SOURCE$bpe_sha256)) {
    path <- file.path(folder, "gpt2", file)
    openwebtext_download_file(paste0(OPENWEBTEXT_SOURCE$bpe_base, file), path, paste("GPT-2 BPE", file))
    if (digest::digest(file = path, algo = "sha256") != OPENWEBTEXT_SOURCE$bpe_sha256[[file]])
      stop(path, " differs from the GPT-2 file that tiktoken expects; delete it and run again")
  }
  invisible(TRUE)
}
# The tokenizer of the C++ engine: ranks = every token but <|endoftext|>.
openwebtext_tokenizer <- function(folder) {
  openwebtext_bpe_files(folder)
  openwebtext_cpp_load()
  bytes <- openwebtext_token_bytes(folder)
  list(ptr = .openwebtext_cpp$owt_bpe_create(bytes[seq_len(OPENWEBTEXT_SOURCE$eot)]), bytes = bytes)
}
# Token ids (0-based, as tiktoken) of the documents, each followed by eot unless eot = NA.
# Attribute "lengths": tokens per document.
openwebtext_encode <- function(tokenizer, docs, eot = NA_integer_)
  .openwebtext_cpp$owt_bpe_encode(tokenizer$ptr, enc2utf8(as.character(docs)), if (is.na(eot)) -1L else as.integer(eot))
openwebtext_decode_bytes <- function(bytes, ids) {
  text <- rawToChar(unlist(bytes[as.integer(ids) + 1L], use.names = FALSE))
  Encoding(text) <- "UTF-8"
  iconv(text, "UTF-8", "UTF-8", sub = "?")
}

# URLs of the parquet files, from the Hugging Face dataset viewer (falls back to the known
# file names of the export).
openwebtext_parquet_urls <- function(n_files) {
  files <- tryCatch({
    js <- jsonlite::fromJSON(OPENWEBTEXT_SOURCE$parquet_api)$parquet_files
    js <- js[js$split == "train" & js$config == "plain_text", , drop = FALSE]
    js <- js[order(js$filename), , drop = FALSE]
    stats::setNames(js$url, js$filename)
  }, error = function(e) NULL)
  if (!length(files)) {
    names <- sprintf("%04d.parquet", seq_len(n_files) - 1L)
    files <- stats::setNames(paste0(OPENWEBTEXT_SOURCE$parquet_base, names), names)
  }
  head(files, n_files)
}

openwebtext_read_parquet_text <- function(path) {
  df <- if (requireNamespace("nanoparquet", quietly = TRUE)) nanoparquet::read_parquet(path, col_select = "text") else
    if (requireNamespace("arrow", quietly = TRUE)) as.data.frame(arrow::read_parquet(path, col_select = "text")) else
    stop("Reading OpenWebText needs the R package nanoparquet: install.packages('nanoparquet')")
  text <- df[["text"]]
  if (!is.character(text)) stop("No text column in ", path)
  enc2utf8(text)
}

# Documents of the first parquet_files parquet files of the corpus (downloaded once into
# data_root/openwebtext/raw/): text (UTF-8), the parquet file and the row of every document.
openwebtext_source_documents <- function(folder, parquet_files = 1L) {
  urls <- openwebtext_parquet_urls(parquet_files)
  text <- character(0); source <- character(0); row <- integer(0)
  for (k in seq_along(urls)) {
    path <- file.path(folder, "raw", names(urls)[k])
    openwebtext_download_file(urls[[k]], path, paste("OpenWebText", names(urls)[k], "(about 300 MB)"))
    docs <- openwebtext_read_parquet_text(path)
    text <- c(text, docs)
    source <- c(source, rep(names(urls)[k], length(docs)))
    row <- c(row, seq_along(docs))
  }
  list(text = text, source = source, row = row)
}

# Builds data_root/openwebtext/{train,val,test}.bin, meta.json and documents.csv.
# train_mb, val_mb, test_mb: text size of each set in MB of UTF-8 bytes (1 MB = 10^6 bytes).
# seed: document shuffle (2357, the split seed of nanoGPT's prepare.py).
# parquet_files: parquet files of the corpus to draw documents from (one file holds about
# 100,000 documents, about 500 MB of text). keep_raw = FALSE deletes the downloaded parquet
# files afterwards. documents: NULL downloads the corpus, or list(text, source, row) of
# documents to cut instead (for example OpenWebText text obtained another way).
openwebtext_prepare <- function(data_root = file.path(ROOT, "data"), train_mb = 30, val_mb = 10, test_mb = 10,
                                seed = 2357L, parquet_files = 1L, keep_raw = TRUE, overwrite = FALSE,
                                documents = NULL) {
  folder <- openwebtext_folder(data_root)
  bins <- file.path(folder, paste0(OPENWEBTEXT_SPLITS, ".bin"))
  if (!overwrite && all(file.exists(c(bins, file.path(folder, "meta.json"))))) return(invisible(folder))
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  t0 <- now_seconds()
  tokenizer <- openwebtext_tokenizer(folder)
  docs <- documents %||% openwebtext_source_documents(folder, parquet_files)
  keep <- !is.na(docs$text) & nzchar(docs$text)
  if (any(!keep)) message(sum(!keep), " empty documents left out")
  text <- enc2utf8(docs$text[keep]); source <- docs$source[keep]; row <- docs$row[keep]
  targets <- c(train = train_mb, val = val_mb, test = test_mb) * 1e6
  bytes <- as.numeric(nchar(text, type = "bytes"))
  if (sum(bytes) < sum(targets)) stop("The documents hold only ", round(sum(bytes) / 1e6, 1),
                                      " MB of text; increase parquet_files")
  # Shuffled document order; the training set takes documents in this order until it holds at
  # least train_mb MB, then the validation set, then the test set.
  order <- openwebtext_with_rng(openwebtext_rng_stream(seed), sample.int(length(text)))
  last <- cumsum(bytes[order])
  ends <- integer(3)
  base <- 0
  for (k in 1:3) {
    ends[k] <- which(last - base >= targets[[k]])[1]
    if (is.na(ends[k])) stop("The documents do not fill the three sets; increase parquet_files")
    base <- last[ends[k]]
  }
  pieces <- list(train = order[seq_len(ends[1])], val = order[(ends[1] + 1L):ends[2]],
                 test = order[(ends[2] + 1L):ends[3]])
  docs_csv <- list(); meta_tokens <- meta_docs <- meta_bytes <- list()
  for (split in OPENWEBTEXT_SPLITS) {
    idx <- pieces[[split]]
    message(sprintf("Tokenizing %s: %d documents, %.2f MB ...", split, length(idx), sum(bytes[idx]) / 1e6))
    ids <- openwebtext_encode(tokenizer, text[idx], OPENWEBTEXT_SOURCE$eot)
    lengths <- attr(ids, "lengths")
    stopifnot(length(ids) == sum(lengths), all(ids >= 0L & ids < OPENWEBTEXT_SOURCE$vocab_size))
    con <- file(file.path(folder, paste0(split, ".bin")), "wb")
    writeBin(as.integer(ids), con, size = 2L, endian = "little")
    close(con)
    docs_csv[[split]] <- data.frame(split = split, source_file = source[idx], row = row[idx], bytes = bytes[idx],
                                    tokens = lengths, stringsAsFactors = FALSE)
    meta_tokens[[split]] <- length(ids); meta_docs[[split]] <- length(idx); meta_bytes[[split]] <- sum(bytes[idx])
  }
  utils::write.csv(do.call(rbind, docs_csv), file.path(folder, "documents.csv"), row.names = FALSE)
  json_write(list(benchmark = "OpenWebText cut (GPT-2 BPE tokens)", source = OPENWEBTEXT_SOURCE$dataset,
                  source_files = as.list(unique(source)), source_documents = length(text), shuffle_seed = seed,
                  target_bytes = as.list(targets), bytes = meta_bytes, documents = meta_docs, tokens = meta_tokens,
                  bytes_per_token = as.list(unlist(meta_bytes) / unlist(meta_tokens)),
                  vocab_size = OPENWEBTEXT_SOURCE$vocab_size, eot_token = OPENWEBTEXT_SOURCE$eot,
                  tokenizer = "GPT-2 byte-level BPE (tiktoken gpt2): encode_ordinary(text) + end-of-text token",
                  bpe_sha256 = as.list(OPENWEBTEXT_SOURCE$bpe_sha256), token_dtype = "uint16 little-endian",
                  prepare_seconds = now_seconds() - t0),
             file.path(folder, "meta.json"))
  if (!keep_raw) unlink(file.path(folder, "raw"), recursive = TRUE)
  message(sprintf("OpenWebText ready in %s (%.0f s): %s", folder, now_seconds() - t0,
                  paste(sprintf("%s %d tokens", OPENWEBTEXT_SPLITS, unlist(meta_tokens)), collapse = ", ")))
  invisible(folder)
}

# Random streams: a stream keeps its own generator state, so training batches, the
# two fixed evaluation sets and the initial weights never share random draws. The
# global R generator is restored after every use.
openwebtext_rng_stream <- function(seed) {
  env <- globalenv()
  had <- exists(".Random.seed", envir = env, inherits = FALSE)
  previous <- if (had) get(".Random.seed", envir = env, inherits = FALSE) else NULL
  on.exit(if (had) assign(".Random.seed", previous, envir = env) else
    if (exists(".Random.seed", envir = env, inherits = FALSE)) rm(".Random.seed", envir = env), add = TRUE)
  set.seed(as.integer(seed), kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  stream <- new.env(parent = emptyenv())
  stream$state <- get(".Random.seed", envir = env, inherits = FALSE)
  stream
}
openwebtext_with_rng <- function(stream, code) {
  env <- globalenv()
  had <- exists(".Random.seed", envir = env, inherits = FALSE)
  previous <- if (had) get(".Random.seed", envir = env, inherits = FALSE) else NULL
  assign(".Random.seed", stream$state, envir = env)
  on.exit({
    stream$state <- get(".Random.seed", envir = env, inherits = FALSE)
    if (had) assign(".Random.seed", previous, envir = env) else rm(".Random.seed", envir = env)
  }, add = TRUE)
  force(code)
}

openwebtext_read_bin <- function(path) {
  n <- file.info(path)$size %/% 2
  con <- file(path, "rb")
  on.exit(close(con))
  readBin(con, "integer", n = n, size = 2L, signed = FALSE, endian = "little")
}

# Use the same window sampler for prepared data and the offline checks.
openwebtext_batch_reader <- function(self) {
  force(self)
  # batch_size windows of block_size tokens with uniform start positions
  # 1, ..., n - block_size, and targets shifted by one token: integer matrices of
  # shape batch_size x block_size.
  function(split, batch_size, block_size, stream) {
    if (!split %in% OPENWEBTEXT_SPLITS) stop("Unknown split")
    ids <- self[[split]]
    if (length(ids) <= block_size) stop("Split is shorter than one window")
    starts <- openwebtext_with_rng(stream, sample.int(length(ids) - block_size, batch_size, replace = TRUE))
    index <- outer(starts, seq_len(block_size) - 1L, "+")
    list(x = matrix(ids[index], batch_size, block_size), y = matrix(ids[index + 1L], batch_size, block_size))
  }
}

# The prepared benchmark: token ids are stored 1-based (GPT-2 id + 1) for the engine.
# Prepares the data on first use unless prepare = FALSE. Settings in ... (train_mb, val_mb,
# test_mb, seed, parquet_files) go to openwebtext_prepare(); for data prepared earlier they
# must agree with meta.json (otherwise delete data_root/openwebtext to rebuild).
.openwebtext_cache <- if (exists(".openwebtext_cache", inherits = FALSE)) .openwebtext_cache else new.env(parent = emptyenv())
OpenWebTextData <- function(data_root = file.path(ROOT, "data"), prepare = TRUE, ...) {
  folder <- openwebtext_folder(data_root)
  paths <- c(file.path(folder, paste0(OPENWEBTEXT_SPLITS, ".bin")), file.path(folder, "meta.json"))
  names(paths) <- c(OPENWEBTEXT_SPLITS, "meta")
  if (any(!file.exists(paths))) {
    if (!prepare) stop("Missing ", paste(paths[!file.exists(paths)], collapse = ", "), "; run openwebtext_prepare()")
    openwebtext_prepare(data_root, ...)
  }
  wanted <- list(...)
  meta <- jsonlite::fromJSON(paths[["meta"]])
  have <- c(train_mb = meta$target_bytes$train / 1e6, val_mb = meta$target_bytes$val / 1e6,
            test_mb = meta$target_bytes$test / 1e6, seed = meta$shuffle_seed)
  for (key in intersect(names(wanted), names(have)))
    if (!isTRUE(all.equal(as.numeric(wanted[[key]]), as.numeric(have[[key]]))))
      stop(sprintf("%s was prepared with %s = %s, not %s. Delete %s to rebuild it (or call openwebtext_prepare(overwrite = TRUE)).",
                   folder, key, format(have[[key]]), format(wanted[[key]]), folder), call. = FALSE)
  # Identity of the data: the token files (meta.json also records the preparation time).
  sha <- vapply(paths[OPENWEBTEXT_SPLITS], function(p) digest::digest(file = p, algo = "sha256"), "")
  key <- paste(sha, collapse = ":")
  if (exists(key, envir = .openwebtext_cache, inherits = FALSE)) return(get(key, envir = .openwebtext_cache))
  self <- new.env(parent = emptyenv())
  self$dataset <- "openwebtext"
  self$label <- OPENWEBTEXT_SOURCE$label
  self$folder <- folder
  self$meta <- meta
  self$vocab_size <- OPENWEBTEXT_SOURCE$vocab_size
  self$sha256 <- sha
  for (split in OPENWEBTEXT_SPLITS) self[[split]] <- openwebtext_read_bin(paths[[split]]) + 1L
  self$sizes <- c(train = length(self$train), val = length(self$val), test = length(self$test))
  self$bytes <- unlist(self$meta$bytes)
  self$tokenizer <- NULL
  tokenizer <- function() {
    if (is.null(self$tokenizer)) self$tokenizer <- openwebtext_tokenizer(folder)
    self$tokenizer
  }
  self$encode <- function(text) as.integer(openwebtext_encode(tokenizer(), paste(text, collapse = "\n"))) + 1L
  self$decode <- function(ids) openwebtext_decode_bytes(tokenizer()$bytes, as.integer(ids) - 1L)
  self$batch <- openwebtext_batch_reader(self)
  assign(key, self, envir = .openwebtext_cache)
  self
}

# Synthetic token data with the same interface (tests and the offline smoke test):
# i.i.d. tokens of a Zipf-like law over vocab_size ids.
SyntheticTokenData <- function(vocab_size = 50257L, sizes = c(train = 200000L, val = 20000L, test = 20000L), seed = 1L) {
  self <- new.env(parent = emptyenv())
  self$dataset <- "synthetic"
  self$label <- "synthetic tokens"
  self$vocab_size <- as.integer(vocab_size)
  self$sha256 <- c(synthetic = paste(vocab_size, paste(sizes, collapse = "-"), seed, sep = ":"))
  p <- 1 / seq_len(vocab_size)
  stream <- openwebtext_rng_stream(seed)
  for (split in OPENWEBTEXT_SPLITS)
    self[[split]] <- openwebtext_with_rng(stream, sample.int(vocab_size, sizes[[split]], replace = TRUE, prob = p))
  self$sizes <- c(train = length(self$train), val = length(self$val), test = length(self$test))
  self$bytes <- c(train = NA_real_, val = NA_real_, test = NA_real_)
  self$decode <- function(ids) paste(as.integer(ids) - 1L, collapse = " ")
  self$batch <- openwebtext_batch_reader(self)
  self
}
