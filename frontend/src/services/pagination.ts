export type PageToken = number | 'ellipsis'

export interface PaginationMeta {
  total: number
  page: number
  limit: number
  totalPages: number
  startIndex: number
  endIndex: number
  hasPrev: boolean
  hasNext: boolean
}

export function computePagination(total: number, page: number, limit: number): PaginationMeta {
  const safeTotal = Math.max(0, Math.floor(Number.isFinite(total) ? total : 0))
  const safeLimit = Math.max(1, Math.floor(Number.isFinite(limit) ? limit : 10))
  const totalPages = Math.max(1, Math.ceil(safeTotal / safeLimit))
  const safePage = Math.max(1, Math.min(Math.floor(Number.isFinite(page) ? page : 1), totalPages))
  const startIndex = safeTotal === 0 ? 0 : (safePage - 1) * safeLimit + 1
  const endIndex = safeTotal === 0 ? 0 : Math.min(safeTotal, safePage * safeLimit)
  return {
    total: safeTotal,
    page: safePage,
    limit: safeLimit,
    totalPages,
    startIndex,
    endIndex,
    hasPrev: safePage > 1,
    hasNext: safePage < totalPages,
  }
}

export function buildPageNumbers(page: number, totalPages: number): PageToken[] {
  const safeTotal = Math.max(1, Math.floor(totalPages))
  const safePage = Math.max(1, Math.min(Math.floor(page), safeTotal))
  if (safeTotal <= 7) {
    return Array.from({ length: safeTotal }, (_, i) => i + 1)
  }
  const pages = new Set<number>([1, safeTotal, safePage - 1, safePage, safePage + 1])
  if (safePage <= 3) {
    pages.add(2); pages.add(3); pages.add(4)
  } else if (safePage >= safeTotal - 2) {
    pages.add(safeTotal - 1); pages.add(safeTotal - 2); pages.add(safeTotal - 3)
  }
  const sorted = Array.from(pages).filter(p => p >= 1 && p <= safeTotal).sort((a, b) => a - b)
  const tokens: PageToken[] = []
  for (let i = 0; i < sorted.length; i++) {
    if (i > 0 && sorted[i] - sorted[i - 1] > 1) tokens.push('ellipsis')
    tokens.push(sorted[i])
  }
  return tokens
}

export function slicePage<T>(items: T[], page: number, limit: number): { items: T[]; meta: PaginationMeta } {
  const meta = computePagination(items.length, page, limit)
  const offset = (meta.page - 1) * meta.limit
  return { items: items.slice(offset, offset + meta.limit), meta }
}
