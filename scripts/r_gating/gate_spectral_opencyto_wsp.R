#!/usr/bin/env Rscript
# scripts/r_gating/gate_spectral_opencyto_wsp.R
#
# Independent R/Bioconductor (`flowCore` + `KernSmooth`) Logicle Biaxial Polygon
# & Quadrant Gating Pipeline + FlowJo v10 Gating-ML 2.0 `.wsp` Exporter + Biaxial QC Sheets.
#
# Usage:
#   Rscript scripts/r_gating/gate_spectral_opencyto_wsp.R <manifest_json> <out_wsp_path> <out_qc_png> <mode: zenodo32 | sdy2869_20>

lib_dir <- Sys.getenv("R_LIBS_USER", unset = "")
if (nzchar(lib_dir) && dir.exists(lib_dir)) {
  .libPaths(c(lib_dir, .libPaths()))
}

suppressPackageStartupMessages({
  library(flowCore)
  library(KernSmooth)
  library(MASS)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript gate_spectral_opencyto_wsp.R <manifest_json> <out_wsp> <out_qc_png> <mode: zenodo32 | sdy2869_20>")
}
manifest_json <- args[1]
out_wsp_path  <- args[2]
out_qc_png    <- args[3]
mode_name     <- args[4]

if (!(mode_name %in% c("zenodo32", "sdy2869_20"))) {
  stop(sprintf("Unsupported mode '%s'. Expected 'zenodo32' or 'sdy2869_20'.", mode_name))
}

# In SDY2869 (AIM panel without CD127/FoxP3), CD25 is an activation marker.
# Set to TRUE only if gating unstimulated samples where CD25hi isolation is desired.
GATE_CD25_TREG_SDY2869 <- FALSE

cat(sprintf("=== Independent R Logicle/openCyto-Polygon .wsp Gating (%s) ===\n", mode_name))

# ------------------------------------------------------------------------------
# Numeric, compensation, and header-mapping utilities
# ------------------------------------------------------------------------------
fmt_coord <- function(x) {
  round(as.numeric(x), 6)
}

safe_quantile <- function(x, prob, fallback) {
  xf <- x[is.finite(x)]
  if (length(xf) == 0L) return(fallback)
  val <- as.numeric(quantile(xf, probs = prob, na.rm = TRUE, names = FALSE))
  if (is.finite(val)) val else fallback
}

safe_median <- function(x, fallback) {
  xf <- x[is.finite(x)]
  if (length(xf) == 0L) return(fallback)
  val <- median(xf, na.rm = TRUE)
  if (is.finite(val)) val else fallback
}

safe_iqr <- function(x, fallback) {
  xf <- x[is.finite(x)]
  if (length(xf) < 4L) return(fallback)
  val <- IQR(xf, na.rm = TRUE)
  if (is.finite(val) && val > 0) val else fallback
}

safe_min <- function(x, fallback_vec) {
  xf <- x[is.finite(x)]
  if (length(xf) > 0L) return(min(xf))
  fb <- fallback_vec[is.finite(fallback_vec)]
  if (length(fb) > 0L) min(fb) else 0
}

safe_max <- function(x, fallback_vec) {
  xf <- x[is.finite(x)]
  if (length(xf) > 0L) return(max(xf))
  fb <- fallback_vec[is.finite(fallback_vec)]
  if (length(fb) > 0L) max(fb) else 262144
}

maybe_compensate <- function(ff) {
  sp_list <- tryCatch(spillover(ff), error = function(e) list())
  valid <- Filter(function(m) is.matrix(m) && is.numeric(m) && nrow(m) == ncol(m) && nrow(m) > 0L, sp_list)
  if (length(valid) == 0L) return(list(ff = ff, compensated = FALSE))
  sp <- valid[[1]]
  if (is.null(colnames(sp)) || !all(colnames(sp) %in% colnames(ff))) {
    return(list(ff = ff, compensated = FALSE))
  }
  if (max(abs(sp - diag(nrow(sp)))) <= 1e-6) {
    return(list(ff = ff, compensated = FALSE))
  }
  ff_comp <- tryCatch(compensate(ff, sp), error = function(e) {
    warning(sprintf("Compensation failed (%s); continuing with raw expression matrix.", conditionMessage(e)))
    NULL
  })
  if (is.null(ff_comp)) return(list(ff = ff, compensated = FALSE))
  list(ff = ff_comp, compensated = TRUE)
}

build_manifest_pns_map <- function(paths) {
  ref_map <- character(0)
  for (p in paths) {
    hdr <- tryCatch(read.FCSheader(p)[[1]], error = function(e) NULL)
    if (is.null(hdr)) next
    par_n <- suppressWarnings(as.integer(hdr[["$PAR"]]))
    if (!is.finite(par_n) || par_n <= 0L) next
    pnn_vec <- character(par_n)
    pns_vec <- character(par_n)
    for (k in seq_len(par_n)) {
      kn <- sprintf("$P%dN", k)
      ks <- sprintf("$P%dS", k)
      pnn_vec[k] <- if (kn %in% names(hdr)) trimws(as.character(hdr[[kn]])) else ""
      pns_vec[k] <- if (ks %in% names(hdr)) trimws(as.character(hdr[[ks]])) else ""
    }
    valid <- nzchar(pnn_vec) & nzchar(pns_vec)
    if (any(valid)) {
      for (k in which(valid)) {
        if (!(pnn_vec[k] %in% names(ref_map))) {
          ref_map[[pnn_vec[k]]] <- pns_vec[k]
        }
      }
    }
  }
  ref_map
}

# ------------------------------------------------------------------------------
# Standard openCyto-style Logicle & 1D non-parametric density estimators
# ------------------------------------------------------------------------------
safe_logicle <- function(ff, ch_name) {
  x <- exprs(ff)[, ch_name]
  xf <- x[is.finite(x)]
  pd <- pData(parameters(ff))
  ch_idx <- match(ch_name, as.character(pd$name))
  pnr <- if (!is.na(ch_idx)) suppressWarnings(as.numeric(pd$range[ch_idx])) else NA_real_
  q9995 <- safe_quantile(xf, 0.9995, 262144)

  is_22bit <- (is.finite(pnr) && pnr > 500000) || (is.finite(q9995) && q9995 > 300000)
  t_top <- if (is_22bit) max(4194304, q9995 * 1.15) else max(262144, q9995 * 1.15)
  m_val <- if (is_22bit) 5.5 else 4.5

  el <- tryCatch(
    estimateLogicle(ff, channels = ch_name, t = t_top, m = m_val),
    error = function(e) NULL
  )

  if (!is.null(el)) {
    fwd <- el@transforms[[ch_name]]@f
    env_f <- environment(fwd)
    w_val <- if (exists("w", envir = env_f, inherits = FALSE)) as.numeric(get("w", envir = env_f)) else 0.5
    a_val <- if (exists("a", envir = env_f, inherits = FALSE)) as.numeric(get("a", envir = env_f)) else 0.0
    t_est <- if (exists("t", envir = env_f, inherits = FALSE)) as.numeric(get("t", envir = env_f)) else t_top
    m_est <- if (exists("m", envir = env_f, inherits = FALSE)) as.numeric(get("m", envir = env_f)) else m_val

    inv <- tryCatch(
      inverseLogicleTransform(trans = el)@transforms[[ch_name]]@f,
      error = function(e) {
        lg_tmp <- logicleTransform(w = w_val, t = t_est, m = m_est, a = a_val)
        inverseLogicleTransform(trans = lg_tmp)@.Data
      }
    )
    return(list(fwd = fwd, inv = inv, t = t_est, m = m_est, w = w_val, a = a_val))
  }

  # Consistent fallback with identical t_top and m_val
  lg <- logicleTransform(w = 0.5, t = t_top, m = m_val, a = 0.0)
  inv_lg <- inverseLogicleTransform(trans = lg)
  list(fwd = lg@.Data, inv = inv_lg@.Data, t = t_top, m = m_val, w = 0.5, a = 0.0)
}

# openCyto::mindensity valley finder + shoulder fallback (upper or lower tail)
mindensity_cut <- function(v, min_cut = 1.25, max_cut = 3.60, fallback_tail_sd = 2.8,
                           side = c("upper", "lower"), scale_m = 1.0, min_sep = 0.25 * scale_m) {
  side <- match.arg(side)
  if (min_cut > max_cut) {
    tmp <- min_cut; min_cut <- max_cut; max_cut <- tmp
  }
  vf <- v[is.finite(v)]
  if (length(vf) < 80L) {
    med <- if (length(vf) > 0L) median(vf) else (min_cut + max_cut) / 2
    offset <- if (side == "upper") 0.5 * scale_m else -0.5 * scale_m
    return(min(max(med + offset, min_cut), max_cut))
  }

  rx <- as.numeric(quantile(vf, c(0.005, 0.998), na.rm = TRUE))
  s_vf <- sd(vf)
  if (!all(is.finite(rx)) || rx[1] >= rx[2] - 1e-6 || !is.finite(s_vf) || s_vf <= 1e-6) {
    return(min(max(median(vf), min_cut), max_cut))
  }

  bw <- max(0.05 * scale_m, 1.06 * s_vf * (length(vf)^(-0.2)))
  kd <- bkde(vf, bandwidth = bw, gridsize = 512L, range.x = rx)
  gx <- kd$x
  gy <- kd$y

  n <- length(gy)
  is_pk <- c(FALSE, (gy[2:(n - 1)] > gy[1:(n - 2)]) & (gy[2:(n - 1)] >= gy[3:n]), FALSE)
  pks <- which(is_pk & gy > 0.03 * max(gy))

  if (length(pks) >= 2L) {
    best_v <- NA_real_
    best_score <- -Inf
    for (i in 1:(length(pks) - 1L)) {
      for (j in (i + 1L):length(pks)) {
        if ((gx[pks[j]] - gx[pks[i]]) < min_sep) next
        seg <- pks[i]:pks[j]
        vmin_idx <- seg[which.min(gy[seg])]
        vx <- gx[vmin_idx]
        if (vx >= min_cut && vx <= max_cut) {
          prom <- min(gy[pks[i]], gy[pks[j]]) - gy[vmin_idx]
          if (prom > best_score) {
            best_score <- prom
            best_v <- vx
          }
        }
      }
    }
    if (is.finite(best_v) && best_score > 0.01 * max(gy)) return(best_v)
  }

  q50 <- median(vf)
  if (side == "upper") {
    neg_sub <- vf[vf <= q50 + 0.35 * scale_m]
    neg_mode <- if (length(neg_sub) >= 30L && diff(range(neg_sub)) > 1e-6) {
      kd0 <- bkde(neg_sub, bandwidth = max(0.04 * scale_m, bw * 0.8), gridsize = 256L)
      kd0$x[which.max(kd0$y)]
    } else q50
    lhs <- vf[vf <= neg_mode]
    mad_lhs <- if (length(lhs) >= 20L) median(abs(neg_mode - lhs)) * 1.4826 else mad(vf)
    if (!is.finite(mad_lhs)) mad_lhs <- 0.15 * scale_m
    mad_lhs <- max(0.08 * scale_m, min(mad_lhs, 0.35 * scale_m))
    cut <- neg_mode + fallback_tail_sd * mad_lhs
  } else {
    pos_sub <- vf[vf >= q50 - 0.50 * scale_m]
    pos_mode <- if (length(pos_sub) >= 30L && diff(range(pos_sub)) > 1e-6) {
      kd0 <- bkde(pos_sub, bandwidth = max(0.04 * scale_m, bw * 0.8), gridsize = 256L)
      kd0$x[which.max(kd0$y)]
    } else q50
    rhs <- vf[vf >= pos_mode]
    mad_rhs <- if (length(rhs) >= 20L) median(abs(rhs - pos_mode)) * 1.4826 else mad(vf)
    if (!is.finite(mad_rhs)) mad_rhs <- 0.18 * scale_m
    mad_rhs <- max(0.08 * scale_m, min(mad_rhs, 0.45 * scale_m))
    cut <- pos_mode - fallback_tail_sd * mad_rhs
  }
  min(max(cut, min_cut), max_cut)
}

# ------------------------------------------------------------------------------
# FlowJo v10 Gating-ML 2.0 XML helpers
# ------------------------------------------------------------------------------
xml_esc <- function(s) {
  s <- gsub("&", "&amp;", as.character(s), fixed = TRUE)
  s <- gsub("<", "&lt;", s, fixed = TRUE)
  s <- gsub(">", "&gt;", s, fixed = TRUE)
  s <- gsub("\"", "&quot;", s, fixed = TRUE)
  s
}

path_to_file_uri <- function(p) {
  ap <- normalizePath(p, winslash = "/", mustWork = FALSE)
  if (startsWith(ap, "/")) paste0("file://", ap) else paste0("file:///", ap)
}

rect_gate_xml <- function(gid, ch1, min1, max1, ch2 = NULL, min2 = NULL, max2 = NULL, parent_gid = NULL) {
  if (is.na(min1) || is.na(max1)) stop(sprintf("Non-valid NA bound in RectangleGate '%s' (%s)", gid, ch1))
  a1 <- ""
  if (is.finite(min1)) a1 <- paste0(a1, sprintf(' gating:min="%.6f"', min1))
  if (is.finite(max1)) a1 <- paste0(a1, sprintf(' gating:max="%.6f"', max1))
  d1 <- sprintf('              <gating:dimension%s><data-type:fcs-dimension data-type:name="%s"/></gating:dimension>', a1, xml_esc(ch1))

  p_attr <- if (!is.null(parent_gid)) sprintf(' gating:parent_id="%s_g"', xml_esc(parent_gid)) else ""

  if (is.null(ch2)) {
    return(paste(
      sprintf('            <Gate gating:id="%s">', xml_esc(gid)),
      sprintf('              <gating:RectangleGate gating:id="%s_g"%s>', xml_esc(gid), p_attr),
      d1,
      '              </gating:RectangleGate>',
      '            </Gate>',
      sep = "\n"
    ))
  }
  if (is.na(min2) || is.na(max2)) stop(sprintf("Non-valid NA bound in RectangleGate '%s' (%s)", gid, ch2))
  a2 <- ""
  if (is.finite(min2)) a2 <- paste0(a2, sprintf(' gating:min="%.6f"', min2))
  if (is.finite(max2)) a2 <- paste0(a2, sprintf(' gating:max="%.6f"', max2))
  d2 <- sprintf('              <gating:dimension%s><data-type:fcs-dimension data-type:name="%s"/></gating:dimension>', a2, xml_esc(ch2))

  paste(
    sprintf('            <Gate gating:id="%s">', xml_esc(gid)),
    sprintf('              <gating:RectangleGate gating:id="%s_g"%s>', xml_esc(gid), p_attr),
    d1, d2,
    '              </gating:RectangleGate>',
    '            </Gate>',
    sep = "\n"
  )
}

poly_gate_xml <- function(gid, ch_x, ch_y, vx, vy, parent_gid = NULL) {
  if (length(vx) != length(vy) || length(vx) < 3L || !all(is.finite(vx)) || !all(is.finite(vy))) {
    stop(sprintf("Invalid polygon vertices in PolygonGate '%s' (%s vs %s)", gid, ch_x, ch_y))
  }
  p_attr <- if (!is.null(parent_gid)) sprintf(' gating:parent_id="%s_g"', xml_esc(parent_gid)) else ""
  verts <- paste(sprintf(
    '              <gating:vertex><gating:coordinate data-type:value="%.6f"/><gating:coordinate data-type:value="%.6f"/></gating:vertex>',
    vx, vy
  ), collapse = "\n")
  paste(
    sprintf('            <Gate gating:id="%s">', xml_esc(gid)),
    sprintf('              <gating:PolygonGate gating:id="%s_g"%s>', xml_esc(gid), p_attr),
    sprintf('              <gating:dimension><data-type:fcs-dimension data-type:name="%s"/></gating:dimension>', xml_esc(ch_x)),
    sprintf('              <gating:dimension><data-type:fcs-dimension data-type:name="%s"/></gating:dimension>', xml_esc(ch_y)),
    verts,
    '              </gating:PolygonGate>',
    '            </Gate>',
    sep = "\n"
  )
}

transforms_xml <- function(lg_cache) {
  if (length(lg_cache) == 0L) return("")
  blocks <- vapply(names(lg_cache), function(ch) {
    lg <- lg_cache[[ch]]
    paste(
      sprintf('        <transforms:logicle transforms:T="%.6f" transforms:W="%.6f" transforms:M="%.6f" transforms:A="%.6f">',
              lg$t, lg$w, lg$m, lg$a),
      sprintf('          <data-type:parameter data-type:name="%s"/>', xml_esc(ch)),
      '        </transforms:logicle>',
      sep = "\n"
    )
  }, character(1))
  paste(
    '      <Transforms>',
    paste(blocks, collapse = "\n"),
    '      </Transforms>',
    sep = "\n"
  )
}

# Point-in-polygon ray casting on native coordinates
pip_mask <- function(px, py, vx, vy) {
  n <- length(px)
  nv <- length(vx)
  inside <- rep(FALSE, n)
  j <- nv
  for (i in seq_len(nv)) {
    xi <- vx[i]; yi <- vy[i]
    xj <- vx[j]; yj <- vy[j]
    cond <- ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-30) + xi)
    cond[is.na(cond)] <- FALSE
    inside <- xor(inside, cond)
    j <- i
  }
  inside & is.finite(px) & is.finite(py)
}

pop_node_xml <- function(name, cnt, gate_xml_str, children_xml_vec = character(0)) {
  sub_block <- if (length(children_xml_vec) > 0L) {
    paste0("            <Subpopulations>\n", paste(children_xml_vec, collapse = "\n"), "\n            </Subpopulations>\n")
  } else ""
  paste0(
    sprintf('          <Population name="%s" count="%d">\n', xml_esc(name), as.integer(cnt)),
    gate_xml_str, "\n",
    sub_block,
    '          </Population>'
  )
}

# ------------------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------------------
manifest <- fromJSON(manifest_json)
files_df <- as.data.frame(manifest$files, stringsAsFactors = FALSE)
if (nrow(files_df) == 0L) stop("Manifest contains zero FCS files.")

manifest_pns_map <- if (mode_name == "sdy2869_20") build_manifest_pns_map(files_df$path) else character(0)

sample_xml_blocks <- character(0)
sample_ref_blocks <- character(0)
qc_records <- list()

# Tolerance for float32-safe non-overlap between <= vmax and >= vmin in WSPGateParserV12
eps <- 1e-3

for (idx in seq_len(nrow(files_df))) {
  set.seed(42L + idx)
  fcs_path <- files_df$path[idx]
  donor_id <- files_df$donor_id[idx]
  fname    <- basename(fcs_path)

  ff_raw <- suppressWarnings(read.FCS(fcs_path, transformation = FALSE, truncate_max_range = FALSE))
  comp_res <- maybe_compensate(ff_raw)
  ff <- comp_res$ff
  mat <- exprs(ff)
  n_tot <- nrow(mat)
  kw <- keyword(ff)
  btim_val <- if (!is.null(kw[["$BTIM"]])) as.character(kw[["$BTIM"]]) else "00:00:00"
  fil_val  <- if (!is.null(kw[["$FIL"]]))  as.character(kw[["$FIL"]])  else fname

  # Map marker name -> exact $PnN column name
  pd <- pData(parameters(ff))
  pnn <- trimws(as.character(pd$name))
  pns <- ifelse(is.na(pd$desc), "", trimws(as.character(pd$desc)))

  if (mode_name == "sdy2869_20" && all(pns == "")) {
    if (length(manifest_pns_map) > 0L) {
      for (k_i in seq_along(pnn)) {
        if (pnn[k_i] %in% names(manifest_pns_map)) pns[k_i] <- manifest_pns_map[[pnn[k_i]]]
      }
    } else {
      warning(sprintf("All manifest FCS files lack $PnS; applying static SDY2869 fallback for %s. Verify BV510-A marker assignment.", fname))
      sdy2869_fallback_map <- c(
        "APC-A" = "CD40L", "APC-Cy7-A" = "L_D", "Alexa Fluor 488-A" = "OX40",
        "Alexa Fluor 700-A" = "CD45", "BUV395-A" = "CXCR6", "BUV496-A" = "CD3",
        "BUV615-A" = "CD49a", "BUV661-A" = "PD-1", "BUV805-A" = "CD8",
        "BV421-A" = "CCR7", "BV510-A" = "", "BV570-A" = "CD45RA",
        "BV605-A" = "CD25", "BV650-A" = "CD4", "BV711-A" = "CD69",
        "BV750-A" = "CXCR5", "PE-A" = "4-1BB", "PE-Cy7-A" = "CD56",
        "PerCP-Cy5.5-A" = "CD19"
      )
      for (k_i in seq_along(pnn)) {
        if (pnn[k_i] %in% names(sdy2869_fallback_map)) pns[k_i] <- sdy2869_fallback_map[[pnn[k_i]]]
      }
    }
  }

  find_ch <- function(patterns_pns, patterns_pnn = character(0)) {
    for (pt in patterns_pns) {
      hit <- which(grepl(pt, pns, ignore.case = TRUE))
      if (length(hit) >= 1L) return(pnn[hit[1]])
    }
    for (pt in patterns_pnn) {
      hit <- which(grepl(pt, pnn, ignore.case = TRUE))
      if (length(hit) >= 1L) return(pnn[hit[1]])
    }
    stop(sprintf("Missing channel for %s in %s", paste(c(patterns_pns, patterns_pnn), collapse = "/"), fname))
  }

  ch_fsca <- find_ch(character(0), c("^FSC-A$"))
  ch_fsch <- find_ch(character(0), c("^FSC-H$"))
  ch_ssca <- find_ch(character(0), c("^SSC-A$"))
  ch_viab <- find_ch(c("^DEAD$", "LIVE.*DEAD", "^L_D$", "^LD$", "^L/D$", "^FVD$", "Viab"), c("LIVE.*DEAD"))
  ch_cd45 <- find_ch(c("^CD45$"))
  ch_cd3  <- find_ch(c("^CD3$"))
  ch_cd4  <- find_ch(c("^CD4$"))
  ch_cd8  <- find_ch(c("^CD8$"))
  ch_cd19 <- find_ch(c("^CD19$", "^CD14/19$", "^CD14_19$"))
  ch_cd56 <- find_ch(c("^CD56$"))
  ch_ra   <- find_ch(c("^CD45RA$"))
  ch_ccr7 <- find_ch(c("^CCR7$"))
  ch_cd25 <- find_ch(c("^CD25$"))

  # Per-sample cache of Logicle transforms for consistent gating & XML <Transforms> export
  lg_cache <- list()
  get_lg <- function(ch) {
    if (is.null(lg_cache[[ch]])) lg_cache[[ch]] <<- safe_logicle(ff, ch)
    lg_cache[[ch]]
  }

  get_cut_raw <- function(ch, parent_m, min_c = 1.40, max_c = 3.40, sd_fb = 2.8, side = "upper") {
    lg <- get_lg(ch)
    scale_m <- lg$m / 4.5
    vl <- lg$fwd(mat[, ch])
    cl <- mindensity_cut(
      vl[parent_m],
      min_cut = min_c * scale_m,
      max_cut = max_c * scale_m,
      fallback_tail_sd = sd_fb,
      side = side,
      scale_m = scale_m
    )
    raw_cut <- fmt_coord(lg$inv(cl))
    list(raw = raw_cut, logicle = lg$fwd(raw_cut), fwd = lg$fwd, inv = lg$inv, m = lg$m)
  }

  gid_p <- sprintf("S%d", idx)
  gid_sing <- paste0(gid_p, "_sing")
  gid_live <- paste0(gid_p, "_live")
  gid_cd45 <- paste0(gid_p, "_cd45")

  # 1. Singlets polygon in native (FSC-A, FSC-H), scaled to instrument range
  fsca <- mat[, ch_fsca]; fsch <- mat[, ch_fsch]; ssca <- mat[, ch_ssca]
  fsc_pos <- fsca[is.finite(fsca) & fsca > 0]
  ssc_pos <- ssca[is.finite(ssca) & ssca > 0]
  fsc_max <- fmt_coord(safe_quantile(fsc_pos, 0.995, 262144) * 1.02)
  ssc_max <- fmt_coord(safe_quantile(ssc_pos, 0.995, 262144) * 1.02)

  fsc_debris <- 0.05 * fsc_max
  ssc_debris <- max(1000, 0.01 * ssc_max)

  val_sc <- is.finite(fsca) & is.finite(fsch) & is.finite(ssca) &
            fsca > fsc_debris & fsch > fsc_debris & ssca > ssc_debris & fsca < fsc_max
  sub_sc <- which(val_sc)
  if (length(sub_sc) < 50L) sub_sc <- which(is.finite(fsca) & is.finite(fsch) & fsca > 0 & fsch > 0)
  if (length(sub_sc) > 20000L) sub_sc <- sample(sub_sc, 20000L)

  fit_sg <- tryCatch(rlm(fsch[sub_sc] ~ fsca[sub_sc]), error = function(e) lm(fsch[sub_sc] ~ fsca[sub_sc]))
  b0 <- as.numeric(coef(fit_sg)[1])
  b1 <- as.numeric(coef(fit_sg)[2])
  if (!is.finite(b0) || !is.finite(b1) || b1 <= 0) { b0 <- 0; b1 <- 1 }

  resid_sg <- fsch[sub_sc] - (b0 + b1 * fsca[sub_sc])
  mad_sg <- max(0.03 * fsc_max, median(abs(resid_sg - median(resid_sg, na.rm = TRUE)), na.rm = TRUE) * 1.4826 * 3.8)
  x_lo <- fmt_coord(max(fsc_debris, safe_quantile(fsca[val_sc], 0.01, fsc_debris)))
  x_hi <- fmt_coord(max(x_lo + 1000, fsc_max))

  y_hi_lo <- fmt_coord(b0 + b1 * x_lo + mad_sg * 0.85)
  y_hi_hi <- fmt_coord(b0 + b1 * x_hi + mad_sg * 0.85)
  y_lo_lo <- fmt_coord(min(y_hi_lo - 1000, max(0.01 * fsc_max, b0 + b1 * x_lo - mad_sg)))
  y_lo_hi <- fmt_coord(min(y_hi_hi - 1000, max(0.01 * fsc_max, b0 + b1 * x_hi - mad_sg)))

  vx_sg <- c(x_lo, x_hi, x_hi, x_lo)
  vy_sg <- c(y_lo_lo, y_lo_hi, y_hi_hi, y_hi_lo)
  m_sing <- pip_mask(fsca, fsch, vx_sg, vy_sg)

  # 2. Live cells (Viability negative tailgate + positive SSC-A rectangle)
  c_viab <- get_cut_raw(ch_viab, m_sing, min_c = 1.60, max_c = 3.50, sd_fb = 3.2, side = "upper")
  ssc_live_lo <- fmt_coord(max(1000, 0.008 * ssc_max))
  m_live <- m_sing & is.finite(mat[, ch_viab]) & (mat[, ch_viab] <= c_viab$raw) &
            is.finite(ssca) & (ssca >= ssc_live_lo) & (ssca <= ssc_max)

  # 3. CD45+ Leukocytes (lower-shoulder fallback preserves monocytes on unimodal PBMCs)
  c_cd45 <- get_cut_raw(ch_cd45, if (sum(m_live) >= 80L) m_live else m_sing,
                        min_c = 1.00, max_c = 3.10, sd_fb = 4.0, side = "lower")
  m_cd45 <- m_live & is.finite(mat[, ch_cd45]) & (mat[, ch_cd45] >= c_cd45$raw)

  if (mode_name == "zenodo32") {
    ch_cd14  <- find_ch(c("^CD14$"))
    ch_cd16  <- find_ch(c("^CD16$"))
    ch_hladr <- find_ch(c("^HLADR$", "HLA.*DR"))
    ch_cd27  <- find_ch(c("^CD27$"))

    c_cd3  <- get_cut_raw(ch_cd3,  if (sum(m_cd45) >= 80L) m_cd45 else m_live, 1.50, 3.30, 2.7)
    c_cd14 <- get_cut_raw(ch_cd14, if (sum(m_cd45) >= 80L) m_cd45 else m_live, 1.55, 3.30, 2.8)

    t_ref_mask <- m_cd45 & is.finite(mat[, ch_cd3]) & (mat[, ch_cd3] >= c_cd3$raw)
    if (sum(t_ref_mask) < 30L) t_ref_mask <- m_cd45
    ssc_med_l <- safe_median(ssca[t_ref_mask], safe_quantile(ssca[m_cd45], 0.35, 0.2 * ssc_max))
    ssc_iqr_l <- safe_iqr(ssca[t_ref_mask], max(2000, 0.08 * ssc_max))

    scale_m14 <- c_cd14$m / 4.5
    cd14_low_nc <- fmt_coord(min(
      c_cd14$inv(max(0.80 * scale_m14, c_cd14$logicle - 0.55 * scale_m14)),
      c_cd14$raw - 10
    ))

    c14_min <- fmt_coord(min(safe_min(mat[m_cd45, ch_cd14], mat[, ch_cd14]), cd14_low_nc) - 1000)
    c14_max <- fmt_coord(max(safe_max(mat[m_cd45, ch_cd14], mat[, ch_cd14]), c_cd14$raw) + 10000)
    ssc_split <- fmt_coord(ssc_med_l + 1.35 * ssc_iqr_l)
    ss_min  <- fmt_coord(min(safe_min(ssca[m_cd45], ssca), ssc_split - 1000) - 500)
    ss_max  <- fmt_coord(max(safe_max(ssca[m_cd45], ssca), ssc_split + 1000) + 10000)

    # Complementary polygons in (CD14, SSC-A) with strictly parallel boundary separation eps
    vx_mono <- c(cd14_low_nc, c_cd14$raw, c14_max, c14_max, cd14_low_nc)
    vy_mono <- c(ssc_split,   ss_min,     ss_min,  ss_max,  ss_max)

    vx_lym  <- c(c14_min, fmt_coord(c_cd14$raw - eps), fmt_coord(cd14_low_nc - eps), fmt_coord(cd14_low_nc - eps), c14_min)
    vy_lym  <- c(ss_min,  ss_min,                      ssc_split,                    ss_max,                       ss_max)

    m_mono_raw <- m_cd45 & pip_mask(mat[, ch_cd14], ssca, vx_mono, vy_mono)
    m_mono <- m_mono_raw & is.finite(mat[, ch_cd3]) & (mat[, ch_cd3] <= fmt_coord(c_cd3$raw - eps))
    c_cd16_m <- get_cut_raw(ch_cd16, if (sum(m_mono) >= 80L) m_mono else m_cd45, 1.50, 3.30, 2.6)
    m_cmono  <- m_mono & is.finite(mat[, ch_cd16]) & (mat[, ch_cd16] <= fmt_coord(c_cd16_m$raw - eps))
    m_ncmono <- m_mono & is.finite(mat[, ch_cd16]) & (mat[, ch_cd16] >= c_cd16_m$raw)

    m_lym <- m_cd45 & pip_mask(mat[, ch_cd14], ssca, vx_lym, vy_lym)

    # Inside Lymphocytes: CD3+ vs CD3-
    m_cd3p <- m_lym & is.finite(mat[, ch_cd3]) & (mat[, ch_cd3] >= c_cd3$raw)
    m_cd3n <- m_lym & is.finite(mat[, ch_cd3]) & (mat[, ch_cd3] <= fmt_coord(c_cd3$raw - eps))

    # Inside CD3+: NKT-like (CD56+) vs Conventional T (CD56-)
    c_cd56_t <- get_cut_raw(ch_cd56, if (sum(m_cd3p) >= 80L) m_cd3p else m_lym, 1.75, 3.50, 3.0)
    m_nkt   <- m_cd3p & is.finite(mat[, ch_cd56]) & (mat[, ch_cd56] >= c_cd56_t$raw)
    m_tconv <- m_cd3p & is.finite(mat[, ch_cd56]) & (mat[, ch_cd56] <= fmt_coord(c_cd56_t$raw - eps))

    c_cd4 <- get_cut_raw(ch_cd4, if (sum(m_tconv) >= 80L) m_tconv else m_lym, 1.45, 3.30, 2.6)
    c_cd8 <- get_cut_raw(ch_cd8, if (sum(m_tconv) >= 80L) m_tconv else m_lym, 1.50, 3.40, 2.6)
    m_cd4t <- m_tconv & (mat[, ch_cd4] >= c_cd4$raw)                & (mat[, ch_cd8] <= fmt_coord(c_cd8$raw - eps))
    m_cd8t <- m_tconv & (mat[, ch_cd8] >= c_cd8$raw)                & (mat[, ch_cd4] <= fmt_coord(c_cd4$raw - eps))
    m_dnt  <- m_tconv & (mat[, ch_cd4] <= fmt_coord(c_cd4$raw - eps)) & (mat[, ch_cd8] <= fmt_coord(c_cd8$raw - eps))
    m_dpt  <- m_tconv & (mat[, ch_cd4] >= c_cd4$raw)                & (mat[, ch_cd8] >= c_cd8$raw)

    # CD4+ subsets: Treg (CD25hi) vs Non-Treg -> full 4-quadrant CD45RA x CCR7
    c_cd25 <- get_cut_raw(ch_cd25, if (sum(m_cd4t) >= 80L) m_cd4t else m_tconv, 1.85, 3.50, 2.9)
    m_treg   <- m_cd4t & (mat[, ch_cd25] >= c_cd25$raw)
    m_cd4non <- m_cd4t & (mat[, ch_cd25] <= fmt_coord(c_cd25$raw - eps))

    c_ra4   <- get_cut_raw(ch_ra,   if (sum(m_cd4non) >= 80L) m_cd4non else m_tconv, 1.45, 3.30, 2.4)
    c_ccr74 <- get_cut_raw(ch_ccr7, if (sum(m_cd4non) >= 80L) m_cd4non else m_tconv, 1.40, 3.20, 2.3)
    m_cd4_naive <- m_cd4non & (mat[, ch_ra] >= c_ra4$raw)                & (mat[, ch_ccr7] >= c_ccr74$raw)
    m_cd4_tcm   <- m_cd4non & (mat[, ch_ra] <= fmt_coord(c_ra4$raw - eps)) & (mat[, ch_ccr7] >= c_ccr74$raw)
    m_cd4_tem   <- m_cd4non & (mat[, ch_ra] <= fmt_coord(c_ra4$raw - eps)) & (mat[, ch_ccr7] <= fmt_coord(c_ccr74$raw - eps))
    m_cd4_temra <- m_cd4non & (mat[, ch_ra] >= c_ra4$raw)                & (mat[, ch_ccr7] <= fmt_coord(c_ccr74$raw - eps))

    # CD8+ subsets: CD45RA x CCR7
    c_ra8   <- get_cut_raw(ch_ra,   if (sum(m_cd8t) >= 80L) m_cd8t else m_tconv, 1.45, 3.30, 2.4)
    c_ccr78 <- get_cut_raw(ch_ccr7, if (sum(m_cd8t) >= 80L) m_cd8t else m_tconv, 1.40, 3.20, 2.3)
    m_cd8_naive <- m_cd8t & (mat[, ch_ra] >= c_ra8$raw)                & (mat[, ch_ccr7] >= c_ccr78$raw)
    m_cd8_mem   <- m_cd8t & (mat[, ch_ra] <= fmt_coord(c_ra8$raw - eps))
    m_cd8_temra <- m_cd8t & (mat[, ch_ra] >= c_ra8$raw)                & (mat[, ch_ccr7] <= fmt_coord(c_ccr78$raw - eps))

    # Inside CD3-: B cells (CD19+) vs CD19-
    c_cd19 <- get_cut_raw(ch_cd19, if (sum(m_cd3n) >= 80L) m_cd3n else m_lym, 1.50, 3.30, 2.7)
    m_bcell <- m_cd3n & (mat[, ch_cd19] >= c_cd19$raw)
    m_nonb  <- m_cd3n & (mat[, ch_cd19] <= fmt_coord(c_cd19$raw - eps))

    c_cd27b <- get_cut_raw(ch_cd27, if (sum(m_bcell) >= 50L) m_bcell else m_lym, 1.50, 3.30, 2.5)
    m_b_naive <- m_bcell & (mat[, ch_cd27] <= fmt_coord(c_cd27b$raw - eps))
    m_b_mem   <- m_bcell & (mat[, ch_cd27] >= c_cd27b$raw)

    # Inside CD3-CD19-: NK cells (CD56+) vs CD56-
    c_cd56_nk <- get_cut_raw(ch_cd56, if (sum(m_nonb) >= 50L) m_nonb else m_lym, 1.45, 3.25, 2.5)
    m_nk    <- m_nonb & (mat[, ch_cd56] >= c_cd56_nk$raw)
    m_nonnk <- m_nonb & (mat[, ch_cd56] <= fmt_coord(c_cd56_nk$raw - eps))

    # Early CD56bright CD16- NK vs Mature CD56dim/CD16+ NK (NA-guarded)
    scale_m56 <- c_cd56_nk$m / 4.5
    v56_nk <- if (sum(m_nk) >= 20L) c_cd56_nk$fwd(mat[m_nk, ch_cd56]) else numeric(0)
    q85_56 <- safe_quantile(v56_nk, 0.85, c_cd56_nk$logicle + 0.65 * scale_m56)
    cut_56bright_l <- max(c_cd56_nk$logicle + 0.55 * scale_m56, q85_56)
    cut_56bright_raw <- fmt_coord(max(c_cd56_nk$inv(cut_56bright_l), c_cd56_nk$raw + 1.0))

    c_cd16_nk <- get_cut_raw(ch_cd16, if (sum(m_nk) >= 50L) m_nk else m_nonb, 1.45, 3.20, 2.4)
    m_nk_bright <- m_nk & (mat[, ch_cd56] >= cut_56bright_raw) & (mat[, ch_cd16] <= fmt_coord(c_cd16_nk$raw - eps))

    x56_lo <- fmt_coord(c_cd56_nk$raw - 10)
    x56_hi <- fmt_coord(max(safe_max(mat[m_cd45, ch_cd56], mat[, ch_cd56]), cut_56bright_raw) + 10000)
    y16_lo <- fmt_coord(min(safe_min(mat[m_cd45, ch_cd16], mat[, ch_cd16]), c_cd16_nk$raw - 1000) - 1000)
    y16_hi <- fmt_coord(max(safe_max(mat[m_cd45, ch_cd16], mat[, ch_cd16]), c_cd16_nk$raw + 1000) + 10000)

    vx_nkdim <- c(x56_lo, fmt_coord(cut_56bright_raw - eps), fmt_coord(cut_56bright_raw - eps), x56_hi, x56_hi, x56_lo)
    vy_nkdim <- c(y16_lo, y16_lo,                             c_cd16_nk$raw,                  c_cd16_nk$raw, y16_hi, y16_hi)
    m_nk_dim <- m_nk & pip_mask(mat[, ch_cd56], mat[, ch_cd16], vx_nkdim, vy_nkdim)

    # Inside CD56-: separate HLA-DR+ CD16- Dendritic Cells from CD14low CD16+ Monocytes
    c_hladr <- get_cut_raw(ch_hladr, if (sum(m_nonnk) >= 50L) m_nonnk else m_nonb, 1.60, 3.40, 2.6)
    m_dc     <- m_nonnk & (mat[, ch_hladr] >= c_hladr$raw) & (mat[, ch_cd16] <= fmt_coord(c_cd16_nk$raw - eps))
    m_ncm_lo <- m_nonnk & (mat[, ch_hladr] >= c_hladr$raw) & (mat[, ch_cd16] >= c_cd16_nk$raw)

    # Gate IDs for strict Gating-ML 2.0 parent_id chaining
    gid_mraw  <- paste0(gid_p, "_mraw")
    gid_mono  <- paste0(gid_p, "_mono")
    gid_lym   <- paste0(gid_p, "_lym")
    gid_cd3p  <- paste0(gid_p, "_cd3p")
    gid_tc    <- paste0(gid_p, "_tc")
    gid_cd4   <- paste0(gid_p, "_cd4")
    gid_cd4nt <- paste0(gid_p, "_cd4nt")
    gid_cd8   <- paste0(gid_p, "_cd8")
    gid_cd3n  <- paste0(gid_p, "_cd3n")
    gid_b     <- paste0(gid_p, "_b")
    gid_nonb  <- paste0(gid_p, "_nonb")
    gid_nk    <- paste0(gid_p, "_nk")
    gid_nonnk <- paste0(gid_p, "_nonnk")

    xml_mono_raw <- pop_node_xml("Monocyte_Scatter_CD14", sum(m_mono_raw),
      poly_gate_xml(gid_mraw, ch_cd14, ch_ssca, vx_mono, vy_mono, parent_gid = gid_cd45),
      c(
        pop_node_xml("Monocytes", sum(m_mono),
          rect_gate_xml(gid_mono, ch_cd3, -Inf, fmt_coord(c_cd3$raw - eps), parent_gid = gid_mraw),
          c(
            pop_node_xml("Classical monocytes", sum(m_cmono),
              rect_gate_xml(paste0(gid_p, "_cmono"), ch_cd16, -Inf, fmt_coord(c_cd16_m$raw - eps), parent_gid = gid_mono)),
            pop_node_xml("Non-classical monocytes", sum(m_ncmono),
              rect_gate_xml(paste0(gid_p, "_ncmono"), ch_cd16, c_cd16_m$raw, Inf, parent_gid = gid_mono))
          )
        )
      )
    )

    xml_cd4 <- pop_node_xml("CD4 T Cells", sum(m_cd4t),
      rect_gate_xml(gid_cd4, ch_cd4, c_cd4$raw, Inf, ch_cd8, -Inf, fmt_coord(c_cd8$raw - eps), parent_gid = gid_tc),
      c(
        pop_node_xml("CD4+ Tregs", sum(m_treg),
          rect_gate_xml(paste0(gid_p, "_treg"), ch_cd25, c_cd25$raw, Inf, parent_gid = gid_cd4)),
        pop_node_xml("CD4 Non-Treg", sum(m_cd4non),
          rect_gate_xml(gid_cd4nt, ch_cd25, -Inf, fmt_coord(c_cd25$raw - eps), parent_gid = gid_cd4),
          c(
            pop_node_xml("Naive CD4+", sum(m_cd4_naive),
              rect_gate_xml(paste0(gid_p, "_cd4nv"), ch_ra, c_ra4$raw, Inf, ch_ccr7, c_ccr74$raw, Inf, parent_gid = gid_cd4nt)),
            pop_node_xml("Central Memory CD4+", sum(m_cd4_tcm),
              rect_gate_xml(paste0(gid_p, "_cd4cm"), ch_ra, -Inf, fmt_coord(c_ra4$raw - eps), ch_ccr7, c_ccr74$raw, Inf, parent_gid = gid_cd4nt)),
            pop_node_xml("Effector Memory CD4+", sum(m_cd4_tem),
              rect_gate_xml(paste0(gid_p, "_cd4em"), ch_ra, -Inf, fmt_coord(c_ra4$raw - eps), ch_ccr7, -Inf, fmt_coord(c_ccr74$raw - eps), parent_gid = gid_cd4nt)),
            pop_node_xml("TEMRA CD4+", sum(m_cd4_temra),
              rect_gate_xml(paste0(gid_p, "_cd4tm"), ch_ra, c_ra4$raw, Inf, ch_ccr7, -Inf, fmt_coord(c_ccr74$raw - eps), parent_gid = gid_cd4nt))
          )
        )
      )
    )

    xml_cd8 <- pop_node_xml("CD8 T Cells", sum(m_cd8t),
      rect_gate_xml(gid_cd8, ch_cd8, c_cd8$raw, Inf, ch_cd4, -Inf, fmt_coord(c_cd4$raw - eps), parent_gid = gid_tc),
      c(
        pop_node_xml("Naive CD8+", sum(m_cd8_naive),
          rect_gate_xml(paste0(gid_p, "_cd8nv"), ch_ra, c_ra8$raw, Inf, ch_ccr7, c_ccr78$raw, Inf, parent_gid = gid_cd8)),
        pop_node_xml("Memory CD8+", sum(m_cd8_mem),
          rect_gate_xml(paste0(gid_p, "_cd8mm"), ch_ra, -Inf, fmt_coord(c_ra8$raw - eps), parent_gid = gid_cd8)),
        pop_node_xml("TEMRA CD8+", sum(m_cd8_temra),
          rect_gate_xml(paste0(gid_p, "_cd8tm"), ch_ra, c_ra8$raw, Inf, ch_ccr7, -Inf, fmt_coord(c_ccr78$raw - eps), parent_gid = gid_cd8))
      )
    )

    xml_dnt <- pop_node_xml("DN T Cells", sum(m_dnt),
      rect_gate_xml(paste0(gid_p, "_dnt"), ch_cd4, -Inf, fmt_coord(c_cd4$raw - eps), ch_cd8, -Inf, fmt_coord(c_cd8$raw - eps), parent_gid = gid_tc))
    xml_dpt <- pop_node_xml("DP T Cells", sum(m_dpt),
      rect_gate_xml(paste0(gid_p, "_dpt"), ch_cd4, c_cd4$raw, Inf, ch_cd8, c_cd8$raw, Inf, parent_gid = gid_tc))

    xml_b <- pop_node_xml("B cells", sum(m_bcell),
      rect_gate_xml(gid_b, ch_cd19, c_cd19$raw, Inf, parent_gid = gid_cd3n),
      c(
        pop_node_xml("Naive B", sum(m_b_naive),
          rect_gate_xml(paste0(gid_p, "_bnv"), ch_cd27, -Inf, fmt_coord(c_cd27b$raw - eps), parent_gid = gid_b)),
        pop_node_xml("Memory B", sum(m_b_mem),
          rect_gate_xml(paste0(gid_p, "_bmm"), ch_cd27, c_cd27b$raw, Inf, parent_gid = gid_b))
      )
    )

    xml_nk <- pop_node_xml("NK cells", sum(m_nk),
      rect_gate_xml(gid_nk, ch_cd56, c_cd56_nk$raw, Inf, parent_gid = gid_nonb),
      c(
        pop_node_xml("Early NK", sum(m_nk_bright),
          rect_gate_xml(paste0(gid_p, "_nkb"), ch_cd56, cut_56bright_raw, Inf, ch_cd16, -Inf, fmt_coord(c_cd16_nk$raw - eps), parent_gid = gid_nk)),
        pop_node_xml("Mature NK", sum(m_nk_dim),
          poly_gate_xml(paste0(gid_p, "_nkd"), ch_cd56, ch_cd16, vx_nkdim, vy_nkdim, parent_gid = gid_nk))
      )
    )

    xml_lym <- pop_node_xml("Lymphocytes", sum(m_lym),
      poly_gate_xml(gid_lym, ch_cd14, ch_ssca, vx_lym, vy_lym, parent_gid = gid_cd45),
      c(
        pop_node_xml("CD3+", sum(m_cd3p),
          rect_gate_xml(gid_cd3p, ch_cd3, c_cd3$raw, Inf, parent_gid = gid_lym),
          c(
            pop_node_xml("NKT-Like Cells", sum(m_nkt),
              rect_gate_xml(paste0(gid_p, "_nkt"), ch_cd56, c_cd56_t$raw, Inf, parent_gid = gid_cd3p)),
            pop_node_xml("T Cells", sum(m_tconv),
              rect_gate_xml(gid_tc, ch_cd56, -Inf, fmt_coord(c_cd56_t$raw - eps), parent_gid = gid_cd3p),
              c(xml_cd4, xml_cd8, xml_dnt, xml_dpt))
          )
        ),
        pop_node_xml("CD3-", sum(m_cd3n),
          rect_gate_xml(gid_cd3n, ch_cd3, -Inf, fmt_coord(c_cd3$raw - eps), parent_gid = gid_lym),
          c(
            xml_b,
            pop_node_xml("CD19-", sum(m_nonb),
              rect_gate_xml(gid_nonb, ch_cd19, -Inf, fmt_coord(c_cd19$raw - eps), parent_gid = gid_cd3n),
              c(
                xml_nk,
                pop_node_xml("CD56-", sum(m_nonnk),
                  rect_gate_xml(gid_nonnk, ch_cd56, -Inf, fmt_coord(c_cd56_nk$raw - eps), parent_gid = gid_nonb),
                  c(
                    pop_node_xml("Dendritic Cells", sum(m_dc),
                      rect_gate_xml(paste0(gid_p, "_dc"), ch_hladr, c_hladr$raw, Inf, ch_cd16, -Inf, fmt_coord(c_cd16_nk$raw - eps), parent_gid = gid_nonnk)),
                    pop_node_xml("CD14low CD16+ Monocytes", sum(m_ncm_lo),
                      rect_gate_xml(paste0(gid_p, "_ncmlo"), ch_hladr, c_hladr$raw, Inf, ch_cd16, c_cd16_nk$raw, Inf, parent_gid = gid_nonnk))
                  )
                )
              )
            )
          )
        )
      )
    )

    children_cd45 <- c(xml_mono_raw, xml_lym)

    if (length(qc_records) < 3L) {
      qc_records[[length(qc_records) + 1L]] <- list(
        donor = donor_id,
        fsca = fsca, fsch = fsch, vx_sg = vx_sg, vy_sg = vy_sg,
        cd3_l = c_cd3$fwd(mat[m_lym, ch_cd3]), cd19_l = c_cd19$fwd(mat[m_lym, ch_cd19]),
        cut_cd3_l = c_cd3$logicle, cut_cd19_l = c_cd19$logicle, m_cd3 = c_cd3$m, m_cd19 = c_cd19$m,
        cd4_l = c_cd4$fwd(mat[m_tconv, ch_cd4]), cd8_l = c_cd8$fwd(mat[m_tconv, ch_cd8]),
        cut_cd4_l = c_cd4$logicle, cut_cd8_l = c_cd8$logicle, m_cd4 = c_cd4$m, m_cd8 = c_cd8$m,
        ra_l = c_ra4$fwd(mat[m_cd4non, ch_ra]), ccr7_l = c_ccr74$fwd(mat[m_cd4non, ch_ccr7]),
        cut_ra_l = c_ra4$logicle, cut_ccr7_l = c_ccr74$logicle, m_ra = c_ra4$m, m_ccr7 = c_ccr74$m,
        cd14_l = c_cd14$fwd(mat[m_cd45, ch_cd14]), ssc_c45 = ssca[m_cd45],
        vx_mono_l = c_cd14$fwd(vx_mono), vy_mono = vy_mono, m_cd14 = c_cd14$m
      )
    }

  } else {
    # sdy2869_20: 20-color Cytek Aurora Lymphocyte/Activation Panel (no CD14)
    # Density-valley SSC-A lymphocyte gate inside CD45+ (composition-independent)
    f_c45 <- fsca[m_cd45]
    s_c45 <- ssca[m_cd45]
    s_c45_pos <- s_c45[is.finite(s_c45) & s_c45 > 0]
    log10_s <- log10(s_c45_pos)

    ssc_q_lo <- safe_quantile(log10_s, 0.20, log10(max(2000, 0.05 * ssc_max)))
    ssc_q_hi <- safe_quantile(log10_s, 0.95, log10(ssc_max))
    cut_log10_ssc <- mindensity_cut(
      log10_s,
      min_cut = ssc_q_lo,
      max_cut = ssc_q_hi,
      fallback_tail_sd = 2.8,
      side = "upper",
      scale_m = 0.35,
      min_sep = 0.15
    )

    ssc_lym_lo <- fmt_coord(max(1000, 0.006 * ssc_max))
    ssc_lym_hi <- fmt_coord(max(ssc_lym_lo + 1000, 10^cut_log10_ssc))
    fsc_lym_lo <- fmt_coord(safe_quantile(f_c45, 0.01, fsc_debris))
    fsc_lym_hi <- fmt_coord(max(fsc_lym_lo + 1000, safe_quantile(f_c45, 0.95, fsc_max)))

    vx_lym <- c(fsc_lym_lo, fsc_lym_hi, fsc_lym_hi, fsc_lym_lo)
    vy_lym <- c(ssc_lym_lo, ssc_lym_lo, ssc_lym_hi, ssc_lym_hi)
    m_lym <- m_cd45 & pip_mask(fsca, ssca, vx_lym, vy_lym)

    c_cd3  <- get_cut_raw(ch_cd3,  if (sum(m_lym) >= 80L) m_lym else m_cd45, 1.50, 3.30, 2.7)
    m_cd3p <- m_lym & (mat[, ch_cd3] >= c_cd3$raw)
    m_cd3n <- m_lym & (mat[, ch_cd3] <= fmt_coord(c_cd3$raw - eps))

    c_cd56_t <- get_cut_raw(ch_cd56, if (sum(m_cd3p) >= 80L) m_cd3p else m_lym, 1.75, 3.50, 3.0)
    m_nkt   <- m_cd3p & (mat[, ch_cd56] >= c_cd56_t$raw)
    m_tconv <- m_cd3p & (mat[, ch_cd56] <= fmt_coord(c_cd56_t$raw - eps))

    c_cd4 <- get_cut_raw(ch_cd4, if (sum(m_tconv) >= 80L) m_tconv else m_lym, 1.45, 3.30, 2.6)
    c_cd8 <- get_cut_raw(ch_cd8, if (sum(m_tconv) >= 80L) m_tconv else m_lym, 1.50, 3.40, 2.6)
    m_cd4t <- m_tconv & (mat[, ch_cd4] >= c_cd4$raw)                & (mat[, ch_cd8] <= fmt_coord(c_cd8$raw - eps))
    m_cd8t <- m_tconv & (mat[, ch_cd8] >= c_cd8$raw)                & (mat[, ch_cd4] <= fmt_coord(c_cd4$raw - eps))
    m_dnt  <- m_tconv & (mat[, ch_cd4] <= fmt_coord(c_cd4$raw - eps)) & (mat[, ch_cd8] <= fmt_coord(c_cd8$raw - eps))
    m_dpt  <- m_tconv & (mat[, ch_cd4] >= c_cd4$raw)                & (mat[, ch_cd8] >= c_cd8$raw)

    gid_lym   <- paste0(gid_p, "_lym")
    gid_cd3p  <- paste0(gid_p, "_cd3p")
    gid_tc    <- paste0(gid_p, "_tc")
    gid_cd4   <- paste0(gid_p, "_cd4")
    gid_cd4nt <- paste0(gid_p, "_cd4nt")
    gid_cd8   <- paste0(gid_p, "_cd8")
    gid_cd3n  <- paste0(gid_p, "_cd3n")
    gid_nonb  <- paste0(gid_p, "_nonb")

    if (GATE_CD25_TREG_SDY2869) {
      c_cd25 <- get_cut_raw(ch_cd25, if (sum(m_cd4t) >= 80L) m_cd4t else m_tconv, 1.85, 3.50, 2.9)
      m_treg   <- m_cd4t & (mat[, ch_cd25] >= c_cd25$raw)
      m_cd4mem_parent <- m_cd4t & (mat[, ch_cd25] <= fmt_coord(c_cd25$raw - eps))
      mem_parent_gid <- gid_cd4nt
    } else {
      m_cd4mem_parent <- m_cd4t
      mem_parent_gid <- gid_cd4
    }

    c_ra4   <- get_cut_raw(ch_ra,   if (sum(m_cd4mem_parent) >= 80L) m_cd4mem_parent else m_tconv, 1.45, 3.30, 2.4)
    c_ccr74 <- get_cut_raw(ch_ccr7, if (sum(m_cd4mem_parent) >= 80L) m_cd4mem_parent else m_tconv, 1.40, 3.20, 2.3)
    m_cd4_naive <- m_cd4mem_parent & (mat[, ch_ra] >= c_ra4$raw)                & (mat[, ch_ccr7] >= c_ccr74$raw)
    m_cd4_tcm   <- m_cd4mem_parent & (mat[, ch_ra] <= fmt_coord(c_ra4$raw - eps)) & (mat[, ch_ccr7] >= c_ccr74$raw)
    m_cd4_tem   <- m_cd4mem_parent & (mat[, ch_ra] <= fmt_coord(c_ra4$raw - eps)) & (mat[, ch_ccr7] <= fmt_coord(c_ccr74$raw - eps))
    m_cd4_temra <- m_cd4mem_parent & (mat[, ch_ra] >= c_ra4$raw)                & (mat[, ch_ccr7] <= fmt_coord(c_ccr74$raw - eps))

    cd4_mem_xml <- c(
      pop_node_xml("Naive CD4+", sum(m_cd4_naive),
        rect_gate_xml(paste0(gid_p, "_cd4nv"), ch_ra, c_ra4$raw, Inf, ch_ccr7, c_ccr74$raw, Inf, parent_gid = mem_parent_gid)),
      pop_node_xml("Central Memory CD4+", sum(m_cd4_tcm),
        rect_gate_xml(paste0(gid_p, "_cd4cm"), ch_ra, -Inf, fmt_coord(c_ra4$raw - eps), ch_ccr7, c_ccr74$raw, Inf, parent_gid = mem_parent_gid)),
      pop_node_xml("Effector Memory CD4+", sum(m_cd4_tem),
        rect_gate_xml(paste0(gid_p, "_cd4em"), ch_ra, -Inf, fmt_coord(c_ra4$raw - eps), ch_ccr7, -Inf, fmt_coord(c_ccr74$raw - eps), parent_gid = mem_parent_gid)),
      pop_node_xml("TEMRA CD4+", sum(m_cd4_temra),
        rect_gate_xml(paste0(gid_p, "_cd4tm"), ch_ra, c_ra4$raw, Inf, ch_ccr7, -Inf, fmt_coord(c_ccr74$raw - eps), parent_gid = mem_parent_gid))
    )

    cd4_children <- if (GATE_CD25_TREG_SDY2869) {
      c(
        pop_node_xml("CD4+ Tregs", sum(m_treg),
          rect_gate_xml(paste0(gid_p, "_treg"), ch_cd25, c_cd25$raw, Inf, parent_gid = gid_cd4)),
        pop_node_xml("CD4 Non-Treg", sum(m_cd4mem_parent),
          rect_gate_xml(gid_cd4nt, ch_cd25, -Inf, fmt_coord(c_cd25$raw - eps), parent_gid = gid_cd4),
          cd4_mem_xml)
      )
    } else {
      cd4_mem_xml
    }

    c_ra8   <- get_cut_raw(ch_ra,   if (sum(m_cd8t) >= 80L) m_cd8t else m_tconv, 1.45, 3.30, 2.4)
    c_ccr78 <- get_cut_raw(ch_ccr7, if (sum(m_cd8t) >= 80L) m_cd8t else m_tconv, 1.40, 3.20, 2.3)
    m_cd8_naive <- m_cd8t & (mat[, ch_ra] >= c_ra8$raw)                & (mat[, ch_ccr7] >= c_ccr78$raw)
    m_cd8_mem   <- m_cd8t & (mat[, ch_ra] <= fmt_coord(c_ra8$raw - eps))
    m_cd8_temra <- m_cd8t & (mat[, ch_ra] >= c_ra8$raw)                & (mat[, ch_ccr7] <= fmt_coord(c_ccr78$raw - eps))

    c_cd19 <- get_cut_raw(ch_cd19, if (sum(m_cd3n) >= 80L) m_cd3n else m_lym, 1.50, 3.30, 2.7)
    m_bcell <- m_cd3n & (mat[, ch_cd19] >= c_cd19$raw)
    m_nonb  <- m_cd3n & (mat[, ch_cd19] <= fmt_coord(c_cd19$raw - eps))
    c_cd56_nk <- get_cut_raw(ch_cd56, if (sum(m_nonb) >= 50L) m_nonb else m_lym, 1.45, 3.25, 2.5)
    m_nk <- m_nonb & (mat[, ch_cd56] >= c_cd56_nk$raw)

    xml_cd4 <- pop_node_xml("CD4 T Cells", sum(m_cd4t),
      rect_gate_xml(gid_cd4, ch_cd4, c_cd4$raw, Inf, ch_cd8, -Inf, fmt_coord(c_cd8$raw - eps), parent_gid = gid_tc),
      cd4_children)
    xml_cd8 <- pop_node_xml("CD8 T Cells", sum(m_cd8t),
      rect_gate_xml(gid_cd8, ch_cd8, c_cd8$raw, Inf, ch_cd4, -Inf, fmt_coord(c_cd4$raw - eps), parent_gid = gid_tc),
      c(
        pop_node_xml("Naive CD8+", sum(m_cd8_naive),
          rect_gate_xml(paste0(gid_p, "_cd8nv"), ch_ra, c_ra8$raw, Inf, ch_ccr7, c_ccr78$raw, Inf, parent_gid = gid_cd8)),
        pop_node_xml("Memory CD8+", sum(m_cd8_mem),
          rect_gate_xml(paste0(gid_p, "_cd8mm"), ch_ra, -Inf, fmt_coord(c_ra8$raw - eps), parent_gid = gid_cd8)),
        pop_node_xml("TEMRA CD8+", sum(m_cd8_temra),
          rect_gate_xml(paste0(gid_p, "_cd8tm"), ch_ra, c_ra8$raw, Inf, ch_ccr7, -Inf, fmt_coord(c_ccr78$raw - eps), parent_gid = gid_cd8))
      )
    )
    xml_dnt <- pop_node_xml("DN T Cells", sum(m_dnt),
      rect_gate_xml(paste0(gid_p, "_dnt"), ch_cd4, -Inf, fmt_coord(c_cd4$raw - eps), ch_cd8, -Inf, fmt_coord(c_cd8$raw - eps), parent_gid = gid_tc))
    xml_dpt <- pop_node_xml("DP T Cells", sum(m_dpt),
      rect_gate_xml(paste0(gid_p, "_dpt"), ch_cd4, c_cd4$raw, Inf, ch_cd8, c_cd8$raw, Inf, parent_gid = gid_tc))

    xml_lym <- pop_node_xml("Lymphocytes", sum(m_lym),
      poly_gate_xml(gid_lym, ch_fsca, ch_ssca, vx_lym, vy_lym, parent_gid = gid_cd45),
      c(
        pop_node_xml("CD3+", sum(m_cd3p),
          rect_gate_xml(gid_cd3p, ch_cd3, c_cd3$raw, Inf, parent_gid = gid_lym),
          c(
            pop_node_xml("NKT-Like Cells", sum(m_nkt),
              rect_gate_xml(paste0(gid_p, "_nkt"), ch_cd56, c_cd56_t$raw, Inf, parent_gid = gid_cd3p)),
            pop_node_xml("T Cells", sum(m_tconv),
              rect_gate_xml(gid_tc, ch_cd56, -Inf, fmt_coord(c_cd56_t$raw - eps), parent_gid = gid_cd3p),
              c(xml_cd4, xml_cd8, xml_dnt, xml_dpt))
          )
        ),
        pop_node_xml("CD3-", sum(m_cd3n),
          rect_gate_xml(gid_cd3n, ch_cd3, -Inf, fmt_coord(c_cd3$raw - eps), parent_gid = gid_lym),
          c(
            pop_node_xml("B cells", sum(m_bcell),
              rect_gate_xml(paste0(gid_p, "_b"), ch_cd19, c_cd19$raw, Inf, parent_gid = gid_cd3n)),
            pop_node_xml("CD19-", sum(m_nonb),
              rect_gate_xml(gid_nonb, ch_cd19, -Inf, fmt_coord(c_cd19$raw - eps), parent_gid = gid_cd3n),
              c(pop_node_xml("NK cells", sum(m_nk),
                rect_gate_xml(paste0(gid_p, "_nk"), ch_cd56, c_cd56_nk$raw, Inf, parent_gid = gid_nonb)))
            )
          )
        )
      )
    )
    children_cd45 <- c(xml_lym)

    if (length(qc_records) < 3L) {
      qc_records[[length(qc_records) + 1L]] <- list(
        donor = donor_id,
        fsca = fsca, fsch = fsch, vx_sg = vx_sg, vy_sg = vy_sg,
        cd3_l = c_cd3$fwd(mat[m_lym, ch_cd3]), cd19_l = c_cd19$fwd(mat[m_lym, ch_cd19]),
        cut_cd3_l = c_cd3$logicle, cut_cd19_l = c_cd19$logicle, m_cd3 = c_cd3$m, m_cd19 = c_cd19$m,
        cd4_l = c_cd4$fwd(mat[m_tconv, ch_cd4]), cd8_l = c_cd8$fwd(mat[m_tconv, ch_cd8]),
        cut_cd4_l = c_cd4$logicle, cut_cd8_l = c_cd8$logicle, m_cd4 = c_cd4$m, m_cd8 = c_cd8$m,
        ra_l = c_ra4$fwd(mat[m_cd4mem_parent, ch_ra]), ccr7_l = c_ccr74$fwd(mat[m_cd4mem_parent, ch_ccr7]),
        cut_ra_l = c_ra4$logicle, cut_ccr7_l = c_ccr74$logicle, m_ra = c_ra4$m, m_ccr7 = c_ccr74$m,
        cd14_l = NULL, ssc_c45 = NULL, vx_mono_l = NULL, vy_mono = NULL, m_cd14 = NULL
      )
    }
  }

  xml_cd45 <- pop_node_xml("CD45+", sum(m_cd45),
    rect_gate_xml(gid_cd45, ch_cd45, c_cd45$raw, Inf, parent_gid = gid_live), children_cd45)
  xml_live <- pop_node_xml("Live", sum(m_live),
    rect_gate_xml(gid_live, ch_viab, -Inf, c_viab$raw, ch_ssca, ssc_live_lo, ssc_max, parent_gid = gid_sing), c(xml_cd45))
  xml_sing <- pop_node_xml("Singlets", sum(m_sing),
    poly_gate_xml(gid_sing, ch_fsca, ch_fsch, vx_sg, vy_sg, parent_gid = NULL), c(xml_live))

  trans_block <- transforms_xml(lg_cache)
  samp_block <- paste(
    '    <Sample>',
    sprintf('      <DataSet uri="%s" sampleID="%d"/>', xml_esc(path_to_file_uri(fcs_path)), idx),
    '      <Keywords>',
    sprintf('        <Keyword name="$FIL" value="%s"/>', xml_esc(fil_val)),
    sprintf('        <Keyword name="$TOT" value="%d"/>', n_tot),
    sprintf('        <Keyword name="$BTIM" value="%s"/>', xml_esc(btim_val)),
    '      </Keywords>',
    trans_block,
    sprintf('      <SampleNode name="%s" count="%d" sampleID="%d">', xml_esc(fname), n_tot, idx),
    '        <Subpopulations>',
    xml_sing,
    '        </Subpopulations>',
    '      </SampleNode>',
    '    </Sample>',
    sep = "\n"
  )
  sample_xml_blocks <- c(sample_xml_blocks, samp_block)
  sample_ref_blocks <- c(sample_ref_blocks, sprintf('          <SampleRef sampleID="%d"/>', idx))

  if (idx %% 10L == 0L || idx == nrow(files_df)) {
    cat(sprintf("  [%d/%d] %s (%s): tot=%d, cd45+=%d, comp=%s\n",
                idx, nrow(files_df), donor_id, fname, n_tot, sum(m_cd45), comp_res$compensated))
  }
}

groups_block <- paste(
  '  <Groups>',
  sprintf('    <GroupNode name="All Samples" annotation="" owningGroup="All Samples" expanded="1" sortPriority="10" count="%d">',
          length(sample_xml_blocks)),
  '      <Group name="All Samples" live="1" roleID="0">',
  '        <SampleRefs>',
  paste(sample_ref_blocks, collapse = "\n"),
  '        </SampleRefs>',
  '      </Group>',
  '    </GroupNode>',
  '  </Groups>',
  sep = "\n"
)

wsp_doc <- paste(
  '<?xml version="1.0" encoding="UTF-8"?>',
  paste0('<Workspace version="20.0" ',
         'xmlns:gating="http://www.isac-net.org/std/Gating-ML/v2.0/gating" ',
         'xmlns:data-type="http://www.isac-net.org/std/Gating-ML/v2.0/datatypes" ',
         'xmlns:transforms="http://www.isac-net.org/std/Gating-ML/v2.0/transformations">'),
  groups_block,
  '  <SampleList>',
  paste(sample_xml_blocks, collapse = "\n"),
  '  </SampleList>',
  '</Workspace>',
  sep = "\n"
)

dir.create(dirname(out_wsp_path), showWarnings = FALSE, recursive = TRUE)
writeLines(wsp_doc, out_wsp_path)
cat(sprintf("[PASS] Exported FlowJo Gating-ML 2.0 .wsp -> %s (%d samples)\n", out_wsp_path, length(sample_xml_blocks)))

# ------------------------------------------------------------------------------
# Render multi-donor biaxial density-contour + polygon-gate QC sheet
# ------------------------------------------------------------------------------
if (length(qc_records) > 0L) {
  set.seed(101L)
  dir.create(dirname(out_qc_png), showWarnings = FALSE, recursive = TRUE)
  n_r <- length(qc_records)
  n_c <- if (mode_name == "zenodo32") 5L else 4L
  png(out_qc_png, width = 360 * n_c, height = 340 * n_r, res = 150)
  par(mfrow = c(n_r, n_c), mar = c(3.8, 3.8, 2.4, 1.0), mgp = c(2.2, 0.7, 0))

  plot_bi <- function(xv, yv, xl, yl, ttl, vx_c = NULL, hy_c = NULL,
                      poly_x = NULL, poly_y = NULL, x_lim = NULL, y_lim = NULL) {
    ok <- is.finite(xv) & is.finite(yv)
    xv <- xv[ok]; yv <- yv[ok]
    if (length(xv) < 10L) {
      plot.new(); title(main = paste0(ttl, " (sparse)"))
      return(invisible(NULL))
    }
    if (length(xv) > 8000L) { ii <- sample(length(xv), 8000L); xv <- xv[ii]; yv <- yv[ii] }
    if (is.null(x_lim)) x_lim <- as.numeric(quantile(xv, c(0.005, 0.995)))
    if (is.null(y_lim)) y_lim <- as.numeric(quantile(yv, c(0.005, 0.995)))
    smoothScatter(xv, yv, xlab = xl, ylab = yl, main = ttl, nrpoints = 150, xlim = x_lim, ylim = y_lim)
    if (!is.null(vx_c)) abline(v = vx_c, col = "#D9381E", lwd = 1.8, lty = 2)
    if (!is.null(hy_c)) abline(h = hy_c, col = "#D9381E", lwd = 1.8, lty = 2)
    if (!is.null(poly_x) && !is.null(poly_y)) {
      polygon(poly_x, poly_y, border = "#D9381E", lwd = 1.8, lty = 2)
    }
  }

  for (q in qc_records) {
    plot_bi(q$fsca, q$fsch, "FSC-A", "FSC-H", paste0(q$donor, ": Singlets"),
            poly_x = q$vx_sg, poly_y = q$vy_sg)
    plot_bi(q$cd3_l, q$cd19_l, "CD3 (Logicle)", "CD19 (Logicle)", paste0(q$donor, ": CD3 vs CD19"),
            vx_c = q$cut_cd3_l, hy_c = q$cut_cd19_l,
            x_lim = c(-0.3, q$m_cd3 + 0.2), y_lim = c(-0.3, q$m_cd19 + 0.2))
    plot_bi(q$cd4_l, q$cd8_l, "CD4 (Logicle)", "CD8 (Logicle)", paste0(q$donor, ": CD4 vs CD8"),
            vx_c = q$cut_cd4_l, hy_c = q$cut_cd8_l,
            x_lim = c(-0.3, q$m_cd4 + 0.2), y_lim = c(-0.3, q$m_cd8 + 0.2))
    plot_bi(q$ra_l, q$ccr7_l, "CD45RA (Logicle)", "CCR7 (Logicle)", paste0(q$donor, ": CD45RA vs CCR7"),
            vx_c = q$cut_ra_l, hy_c = q$cut_ccr7_l,
            x_lim = c(-0.3, q$m_ra + 0.2), y_lim = c(-0.3, q$m_ccr7 + 0.2))
    if (mode_name == "zenodo32" && !is.null(q$cd14_l)) {
      plot_bi(q$cd14_l, q$ssc_c45, "CD14 (Logicle)", "SSC-A", paste0(q$donor, ": Mono/Lym Polygon"),
              poly_x = q$vx_mono_l, poly_y = q$vy_mono,
              x_lim = c(-0.3, q$m_cd14 + 0.2))
    }
  }
  dev.off()
  cat(sprintf("[PASS] Saved biaxial logicle + polygon QC sheet -> %s\n", out_qc_png))
}
