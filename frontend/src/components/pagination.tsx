import { Button } from './ui/button'
import { buildPageNumbers, computePagination } from '../services/pagination'

interface PaginationProps {
  total: number
  page: number
  limit: number
  pageSizes?: number[]
  label?: string
  disabled?: boolean
  onPageChange: (page: number) => void
  onLimitChange?: (limit: number) => void
}

export function Pagination({
  total,
  page,
  limit,
  pageSizes = [10, 25, 50, 100],
  label = 'items',
  disabled = false,
  onPageChange,
  onLimitChange,
}: PaginationProps) {
  const meta = computePagination(total, page, limit)
  const tokens = buildPageNumbers(meta.page, meta.totalPages)
  return (
    <div className="pagination" role="navigation" aria-label="Pagination">
      <span className="pagination-summary">
        {meta.total === 0
          ? `0 ${label}`
          : `${meta.startIndex}–${meta.endIndex} / ${meta.total} ${label} · Page ${meta.page}/${meta.totalPages}`}
      </span>
      <div className="pagination-controls">
        {onLimitChange && (
          <label className="pagination-size">
            <span>Rows</span>
            <select
              aria-label="Items per page"
              value={meta.limit}
              disabled={disabled}
              onChange={e => onLimitChange(Number(e.target.value))}
            >
              {pageSizes.map(size => (
                <option key={size} value={size}>{size}</option>
              ))}
            </select>
          </label>
        )}
        <Button variant="outline" disabled={disabled || !meta.hasPrev} onClick={() => onPageChange(1)}>First</Button>
        <Button variant="outline" disabled={disabled || !meta.hasPrev} onClick={() => onPageChange(meta.page - 1)}>Prev</Button>
        {tokens.map((token, idx) =>
          token === 'ellipsis' ? (
            <span key={`e-${idx}`} className="pagination-ellipsis">…</span>
          ) : (
            <button
              key={token}
              type="button"
              className={'page-btn' + (token === meta.page ? ' active' : '')}
              aria-current={token === meta.page ? 'page' : undefined}
              disabled={disabled}
              onClick={() => onPageChange(token)}
            >
              {token}
            </button>
          )
        )}
        <Button variant="outline" disabled={disabled || !meta.hasNext} onClick={() => onPageChange(meta.page + 1)}>Next</Button>
        <Button variant="outline" disabled={disabled || !meta.hasNext} onClick={() => onPageChange(meta.totalPages)}>Last</Button>
      </div>
    </div>
  )
}
