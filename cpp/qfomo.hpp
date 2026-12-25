/**
* Copyright (c) 2026 Dan McLeran
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/


#pragma once

#include "include/tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Centroid detection from a per-cell class map, as FOMO models give it (Edge
 * Impulse's "Faster Objects, More Objects"): the network ends in a softmax
 * over the classes of every cell of a coarse grid, class 0 being background,
 * and an object is a group of touching cells whose best foreground class is
 * the same and scores at least a threshold. The decoder reports each group's
 * class, its best score, its size in cells and its centroid, the cell
 * centres weighted by their scores. Integer arithmetic, constant memory, no
 * allocation.
 *
 *   QFomoDecoder<GridHeight, GridWidth, Classes, MaxDetections>
 *       decode(scores, detections, workspace): scores is the model's int8
 *       output, GridHeight x GridWidth cells of Classes scores each (NHWC);
 *       returns how many detections it wrote, strongest first.
 *
 * The scores are compared as stored: for a softmax output (scale 1/256, zero
 * point -128) a threshold of t / 256 in probability is the int8 value
 * t - 128. A cell's weight in the centroid is its score's distance above
 * -128, so a softmax probability.
 *
 * Centroids are in 1/256 of a cell from the grid's top-left corner: a group
 * that is the single cell (r, c) has its centroid at (256 r + 128,
 * 256 c + 128). qFomoToPixels turns a coordinate into input pixels for a
 * grid that is the input downscaled by a whole factor.
 */

namespace tinymind {

    struct QFomoDetection
    {
        uint16_t y;           // centroid row, 1/256 cell
        uint16_t x;           // centroid column, 1/256 cell
        uint16_t cells;       // cells in the group
        uint8_t classIndex;   // 1 .. Classes - 1
        int8_t score;         // the group's best score, as stored
    };

    /**
     * A centroid coordinate (1/256 cell) in input pixels, rounded to
     * nearest, for a grid whose cells are cellPixels input pixels wide;
     * UINT32_MAX if it is larger.
     */
    inline uint32_t qFomoToPixels(uint16_t coordinate, uint32_t cellPixels)
    {
        const uint64_t pixels = (static_cast<uint64_t>(coordinate) * cellPixels + 128u) >> 8;

        return (pixels > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(pixels);
    }

    template<std::size_t GridHeight_, std::size_t GridWidth_, std::size_t Classes_, std::size_t MaxDetections_>
    struct QFomoDecoder
    {
        static constexpr std::size_t GridHeight = GridHeight_;
        static constexpr std::size_t GridWidth = GridWidth_;
        static constexpr std::size_t Classes = Classes_;
        static constexpr std::size_t MaxDetections = MaxDetections_;
        static constexpr std::size_t Cells = GridHeight_ * GridWidth_;

        static_assert(GridHeight_ > 0 && GridWidth_ > 0, "QFomoDecoder: empty grid");
        static_assert(Classes_ >= 2 && Classes_ <= 255, "QFomoDecoder: Classes counts the background, 2 to 255");
        static_assert(MaxDetections_ > 0, "QFomoDecoder: MaxDetections must be at least 1");
        // Cell indices and group sizes are uint16_t; centroid sums of up to
        // Cells weights of 255 times a coordinate below 512 GridHeight fit
        // in uint32_t.
        static_assert(Cells <= 65535u, "QFomoDecoder: at most 65535 cells");
        static_assert(GridHeight_ <= 255u && GridWidth_ <= 255u, "QFomoDecoder: at most 255 cells a side");

        // The class of each cell (0 for none) while the groups are found,
        // and the stack of cells still to visit in the current group.
        struct Workspace
        {
            uint8_t cellClass[Cells];
            uint16_t stack[Cells];
        };

        int8_t threshold;        // a cell counts when its best foreground score is >= threshold
        uint16_t minCells;       // smaller groups are dropped (1 keeps every group)
        bool connectDiagonals;   // 8-connected groups instead of 4-connected

        std::size_t decode(const int8_t* scores, QFomoDetection* detections, Workspace& workspace) const
        {
            for (std::size_t cell = 0; cell < Cells; ++cell)
            {
                const int8_t* const s = scores + cell * Classes_;
                std::size_t best = 1;
                for (std::size_t c = 2; c < Classes_; ++c)
                {
                    if (s[c] > s[best])
                    {
                        best = c;
                    }
                }
                workspace.cellClass[cell] = (s[best] >= threshold) ? static_cast<uint8_t>(best) : 0u;
            }

            std::size_t count = 0;
            for (std::size_t seed = 0; seed < Cells; ++seed)
            {
                const uint8_t cls = workspace.cellClass[seed];
                if (cls == 0u)
                {
                    continue;
                }
                // Flood the group from its first cell in raster order,
                // clearing each cell's class as it is taken.
                uint32_t sumW = 0;
                uint32_t sumY = 0;
                uint32_t sumX = 0;
                uint32_t plainY = 0;
                uint32_t plainX = 0;
                uint16_t cells = 0;
                int8_t best = -128;
                std::size_t top = 0;
                workspace.stack[top++] = static_cast<uint16_t>(seed);
                workspace.cellClass[seed] = 0u;
                while (top > 0u)
                {
                    const std::size_t cell = workspace.stack[--top];
                    const std::size_t r = cell / GridWidth_;
                    const std::size_t c = cell % GridWidth_;
                    const int8_t score = scores[cell * Classes_ + cls];
                    const uint32_t w = static_cast<uint32_t>(static_cast<int32_t>(score) + 128);
                    sumW += w;
                    sumY += w * static_cast<uint32_t>(2u * r + 1u);
                    sumX += w * static_cast<uint32_t>(2u * c + 1u);
                    plainY += static_cast<uint32_t>(2u * r + 1u);
                    plainX += static_cast<uint32_t>(2u * c + 1u);
                    ++cells;
                    if (score > best)
                    {
                        best = score;
                    }
                    for (int dr = -1; dr <= 1; ++dr)
                    {
                        for (int dc = -1; dc <= 1; ++dc)
                        {
                            if ((dr == 0 && dc == 0) || (!connectDiagonals && dr != 0 && dc != 0))
                            {
                                continue;
                            }
                            const int nr = static_cast<int>(r) + dr;
                            const int nc = static_cast<int>(c) + dc;
                            if (nr < 0 || nc < 0 || nr >= static_cast<int>(GridHeight_) ||
                                nc >= static_cast<int>(GridWidth_))
                            {
                                continue;
                            }
                            const std::size_t next = static_cast<std::size_t>(nr) * GridWidth_ +
                                                     static_cast<std::size_t>(nc);
                            if (workspace.cellClass[next] == cls)
                            {
                                workspace.cellClass[next] = 0u;
                                workspace.stack[top++] = static_cast<uint16_t>(next);
                            }
                        }
                    }
                }
                if (cells < minCells)
                {
                    continue;
                }

                QFomoDetection d;
                // (2 r + 1) / 2 cells = (2 r + 1) x 128 in 1/256 cell. A
                // group whose weights are all 0 (scores of -128, possible
                // only with a threshold of -128) takes the plain mean.
                if (sumW == 0u)
                {
                    d.y = static_cast<uint16_t>(centroid(plainY, cells));
                    d.x = static_cast<uint16_t>(centroid(plainX, cells));
                }
                else
                {
                    d.y = static_cast<uint16_t>(centroid(sumY, sumW));
                    d.x = static_cast<uint16_t>(centroid(sumX, sumW));
                }
                d.cells = cells;
                d.classIndex = cls;
                d.score = best;
                count = insert(detections, count, d);
            }
            return count;
        }

    private:
        // round(128 x sum / weights), the weighted mean of 2 r + 1 in 1/256 cell.
        static uint32_t centroid(uint32_t sum, uint32_t weights)
        {
            return static_cast<uint32_t>((static_cast<uint64_t>(sum) * 128u + weights / 2u) / weights);
        }

        // Keeps the MaxDetections strongest, strongest first; a later group
        // goes after an earlier one of the same score.
        static std::size_t insert(QFomoDetection* detections, std::size_t count, const QFomoDetection& d)
        {
            std::size_t at = count;
            while (at > 0u && detections[at - 1u].score < d.score)
            {
                --at;
            }
            if (at >= MaxDetections_)
            {
                return count;
            }
            const std::size_t last = (count < MaxDetections_) ? count : MaxDetections_ - 1u;
            for (std::size_t k = last; k > at; --k)
            {
                detections[k] = detections[k - 1u];
            }
            detections[at] = d;
            return (count < MaxDetections_) ? count + 1u : count;
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t M> constexpr std::size_t QFomoDecoder<H, W, C, M>::GridHeight;
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t M> constexpr std::size_t QFomoDecoder<H, W, C, M>::GridWidth;
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t M> constexpr std::size_t QFomoDecoder<H, W, C, M>::Classes;
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t M> constexpr std::size_t QFomoDecoder<H, W, C, M>::MaxDetections;
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t M> constexpr std::size_t QFomoDecoder<H, W, C, M>::Cells;
#endif

} // namespace tinymind
