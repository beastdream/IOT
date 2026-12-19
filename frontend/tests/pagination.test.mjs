import test from 'node:test'
import assert from 'node:assert/strict'
import { buildPageNumbers, computePagination, slicePage } from '../src/services/pagination.ts'

test('computePagination clamps page bounds and handles empty totals', () => {
  const empty = computePagination(0, 3, 25)
  assert.deepEqual(empty, {
    total: 0,
    page: 1,
    limit: 25,
    totalPages: 1,
    startIndex: 0,
    endIndex: 0,
    hasPrev: false,
    hasNext: false,
  })
  const clamped = computePagination(53, 99, 25)
  assert.equal(clamped.totalPages, 3)
  assert.equal(clamped.page, 3)
  assert.equal(clamped.startIndex, 51)
  assert.equal(clamped.endIndex, 53)
  assert.equal(clamped.hasPrev, true)
  assert.equal(clamped.hasNext, false)
})

test('buildPageNumbers collapses large page ranges cleanly with ellipsis', () => {
  assert.deepEqual(buildPageNumbers(1, 5), [1, 2, 3, 4, 5])
  assert.deepEqual(buildPageNumbers(1, 12), [1, 2, 3, 4, 'ellipsis', 12])
  assert.deepEqual(buildPageNumbers(6, 12), [1, 'ellipsis', 5, 6, 7, 'ellipsis', 12])
  assert.deepEqual(buildPageNumbers(12, 12), [1, 'ellipsis', 9, 10, 11, 12])
})

test('slicePage returns exact slice and metadata for client-side tables', () => {
  const rows = Array.from({ length: 23 }, (_, i) => i + 1)
  const res = slicePage(rows, 2, 10)
  assert.deepEqual(res.items, [11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
  assert.equal(res.meta.page, 2)
  assert.equal(res.meta.totalPages, 3)
  assert.equal(res.meta.hasNext, true)
})
