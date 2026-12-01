write_records <- function(path, ids, values) {
    writeLines(as.vector(rbind(paste0(">", ids), values)), path)
}

predict_shape <- function(sequences, scratch, methylated_positions = NULL) {
    ids <- sequences
    fasta <- file.path(scratch, "input.fa")
    write_records(fasta, ids, sequences)
    methylate <- !is.null(methylated_positions)
    positions_file <- NULL
    output_fasta <- fasta
    if (methylate) {
        marked <- lengths(methylated_positions) > 0L
        if (!any(marked)) return(predict_shape(sequences, scratch))
        positions_file <- file.path(scratch, "positions.fa")
        write_records(
            positions_file, ids[marked],
            vapply(methylated_positions[marked], paste, character(1), collapse = ",")
        )
        output_fasta <- file.path(scratch, "input_methylated.fa")
    }
    shape <- DNAshapeR::getShape(
        fasta, shapeType = c("MGW", "Roll"), methylate = methylate,
        methylatedPosFile = positions_file
    )
    for (kind in names(shape)) {
        lines <- readLines(paste0(output_fasta, ".", kind))
        headers <- lines[startsWith(lines, ">")]
        stopifnot(identical(substring(headers, 2L), ids))
    }
    stopifnot(
        identical(dim(shape$MGW), c(length(sequences), 8L)),
        identical(dim(shape$Roll), c(length(sequences), 7L)),
        all(is.na(shape$MGW[, c(1, 2, 7, 8), drop = FALSE])),
        all(is.na(shape$Roll[, c(1, 7), drop = FALSE]))
    )
    values <- cbind(shape$MGW[, 3:6, drop = FALSE], shape$Roll[, 2:6, drop = FALSE])
    stopifnot(all(is.finite(values)))
    values
}

write_tsv <- function(table, path, compress = FALSE) {
    temp <- tempfile(tmpdir = dirname(path))
    con <- if (compress) gzfile(temp, "wt") else file(temp, "wt")
    tryCatch(
        write.table(table, con, sep = "\t", row.names = FALSE, quote = FALSE),
        finally = close(con)
    )
    stopifnot(file.rename(temp, path))
}

main <- function(output) {
    scratch <- tempfile()
    stopifnot(dir.create(scratch))
    on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
    digits <- expand.grid(rep(list(c("A", "C", "G", "T")), 8L), stringsAsFactors = FALSE)
    sequences <- do.call(paste0, unname(as.list(digits[8:1])))
    stopifnot(length(sequences) == 65536L, !anyDuplicated(sequences))
    positions <- lapply(gregexpr("CG", sequences, fixed = TRUE), function(p) as.integer(p[p > 0L]))
    cut <- substr(sequences, 6L, 7L) == "CG"
    base <- all_cpg <- cut_cpg <- matrix(NA_real_, nrow = length(sequences), ncol = 9)
    for (batch in split(seq_along(sequences), (seq_along(sequences)-1L) %/% 2048L)) {
        base[batch, ] <- predict_shape(sequences[batch], scratch)
        all_cpg[batch, ] <- predict_shape(sequences[batch], scratch, positions[batch])
        cut_cpg[batch, ] <- base[batch, ]
        marked <- batch[cut[batch]]
        if (length(marked)) cut_cpg[marked, ] <- predict_shape(sequences[marked], scratch, rep(list(6L), length(marked)))
    }
    fasta <- file.path(scratch, "all.fa")
    write_records(fasta, sequences, sequences)
    other <- DNAshapeR::getShape(fasta, shapeType = c("HelT", "ProT"))
    result <- data.frame(sequence = sequences,
        mgw_m3 = base[,1], mgw_m2 = base[,2], mgw_m1 = base[,3], mgw_p1 = base[,4],
        roll_cut = base[,8], roll_next = base[,9], helt_cut = other$HelT[,5],
        prot_near = rowMeans(other$ProT[,5:6]), delta_roll_cut = cut_cpg[,9]-base[,9],
        delta_roll_all = all_cpg[,9]-base[,9], delta_mgw_cut = cut_cpg[,2]-base[,2],
        delta_mgw_all = all_cpg[,2]-base[,2])
    stopifnot(all(is.finite(as.matrix(result[-1]))))
    write_tsv(result, output, grepl("\\.gz$", output))
}
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Expected output filename")
main(args[[1]])
