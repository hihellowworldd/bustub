//===----------------------------------------------------------------------===//
//
//                         BusTub
//
// lru_k_replacer.cpp
//
// Identification: src/buffer/lru_k_replacer.cpp
//
// Copyright (c) 2015-2025, Carnegie Mellon University Database Group
//
//===----------------------------------------------------------------------===//

#include "buffer/lru_k_replacer.h"
#include "common/exception.h"

namespace bustub {

/**
 *
 * TODO(P1): Add implementation
 *
 * @brief a new LRUKReplacer.
 * @param num_frames the maximum number of frames the LRUReplacer will be required to store
 */
LRUKReplacer::LRUKReplacer(size_t num_frames, size_t k) : replacer_size_(num_frames), k_(k) {}

/**
 * TODO(P1): Add implementation
 *
 * @brief Find the frame with largest backward k-distance and evict that frame. Only frames
 * that are marked as 'evictable' are candidates for eviction.
 *
 * A frame with less than k historical references is given +inf as its backward k-distance.
 * If multiple frames have inf backward k-distance, then evict frame whose oldest timestamp
 * is furthest in the past.
 *
 * Successful eviction of a frame should decrement the size of replacer and remove the frame's
 * access history.
 *
 * @return the frame ID if a frame is successfully evicted, or `std::nullopt` if no frames can be evicted.
 */
auto LRUKReplacer::Evict() -> std::optional<frame_id_t> {
  std::lock_guard<std::mutex> lock(latch_);
  
  frame_id_t victim_frame = -1;
  size_t max_backward_k_distance = 0;
  size_t oldest_timestamp = std::numeric_limits<size_t>::max();
  
  // Find the frame with the largest backward k-distance
  for (auto& [frame_id, node] : node_store_) {
    if (!node.is_evictable_) {
      continue; // Skip non-evictable frames
    }
    
    size_t backward_k_distance;
    size_t frame_oldest_timestamp;
    
    if (node.history_.size() < k_) {
      // Frame has fewer than k accesses, backward k-distance is +inf
      backward_k_distance = std::numeric_limits<size_t>::max();
      frame_oldest_timestamp = node.history_.front(); // Oldest timestamp
    } else {
      // Frame has k or more accesses, calculate backward k-distance
      backward_k_distance = current_timestamp_ - node.history_.front();
      frame_oldest_timestamp = node.history_.front();
    }
    
    // Choose the frame with the largest backward k-distance
    if (backward_k_distance > max_backward_k_distance) {
      max_backward_k_distance = backward_k_distance;
      victim_frame = frame_id;
      oldest_timestamp = frame_oldest_timestamp;
    } else if (backward_k_distance == max_backward_k_distance && 
               backward_k_distance == std::numeric_limits<size_t>::max()) {
      // Multiple frames have +inf backward k-distance, choose the one with oldest timestamp
      if (frame_oldest_timestamp < oldest_timestamp) {
        victim_frame = frame_id;
        oldest_timestamp = frame_oldest_timestamp;
      }
    }
  }
  
  // If no evictable frame found, return nullopt
  if (victim_frame == -1) {
    return std::nullopt;
  }
  
  // Remove the victim frame and decrement size
  node_store_.erase(victim_frame);
  curr_size_--;
  
  return victim_frame;
}

/**
 * TODO(P1): Add implementation
 *
 * @brief Record the event that the given frame id is accessed at current timestamp.
 * Create a new entry for access history if frame id has not been seen before.
 *
 * If frame id is invalid (ie. larger than replacer_size_), throw an exception. You can
 * also use BUSTUB_ASSERT to abort the process if frame id is invalid.
 *
 * @param frame_id id of frame that received a new access.
 * @param access_type type of access that was received. This parameter is only needed for
 * leaderboard tests.
 */
void LRUKReplacer::RecordAccess(frame_id_t frame_id, [[maybe_unused]] AccessType access_type) {
  std::lock_guard<std::mutex> lock(latch_);
  
  // Validate frame_id
  if (frame_id >= static_cast<frame_id_t>(replacer_size_)) {
    throw std::invalid_argument("Invalid frame_id");
  }
  
  // Increment current timestamp
  current_timestamp_++;
  
  // Create or update the node
  if (node_store_.find(frame_id) == node_store_.end()) {
    // Create new node
    LRUKNode node;
    node.history_.push_back(current_timestamp_);
    node.k_ = k_;
    node.fid_ = frame_id;
    node.is_evictable_ = false;
    node_store_[frame_id] = node;
  } else {
    // Update existing node
    LRUKNode& node = node_store_[frame_id];
    node.history_.push_back(current_timestamp_);
    
    // Keep only the last k timestamps
    if (node.history_.size() > k_) {
      node.history_.pop_front();
    }
  }
}

/**
 * TODO(P1): Add implementation
 *
 * @brief Toggle whether a frame is evictable or non-evictable. This function also
 * controls replacer's size. Note that size is equal to number of evictable entries.
 *
 * If a frame was previously evictable and is to be set to non-evictable, then size should
 * decrement. If a frame was previously non-evictable and is to be set to evictable,
 * then size should increment.
 *
 * If frame id is invalid, throw an exception or abort the process.
 *
 * For other scenarios, this function should terminate without modifying anything.
 *
 * @param frame_id id of frame whose 'evictable' status will be modified
 * @param set_evictable whether the given frame is evictable or not
 */
void LRUKReplacer::SetEvictable(frame_id_t frame_id, bool set_evictable) {
  std::lock_guard<std::mutex> lock(latch_);
  
  // Validate frame_id
  if (frame_id >= static_cast<frame_id_t>(replacer_size_)) {
    throw std::invalid_argument("Invalid frame_id");
  }
  
  // Check if frame exists in node_store_
  auto it = node_store_.find(frame_id);
  if (it == node_store_.end()) {
    return; // Frame not found, terminate without modifying anything
  }
  
  LRUKNode& node = it->second;
  
  // If the evictable status is not changing, do nothing
  if (node.is_evictable_ == set_evictable) {
    return;
  }
  
  // Update evictable status and adjust size
  if (set_evictable) {
    // Setting to evictable: increment size
    node.is_evictable_ = true;
    curr_size_++;
  } else {
    // Setting to non-evictable: decrement size
    node.is_evictable_ = false;
    curr_size_--;
  }
}

/**
 * TODO(P1): Add implementation
 *
 * @brief Remove an evictable frame from replacer, along with its access history.
 * This function should also decrement replacer's size if removal is successful.
 *
 * Note that this is different from evicting a frame, which always remove the frame
 * with largest backward k-distance. This function removes specified frame id,
 * no matter what its backward k-distance is.
 *
 * If Remove is called on a non-evictable frame, throw an exception or abort the
 * process.
 *
 * If specified frame is not found, directly return from this function.
 *
 * @param frame_id id of frame to be removed
 */
void LRUKReplacer::Remove(frame_id_t frame_id) {
  std::lock_guard<std::mutex> lock(latch_);
  
  // Check if frame exists in node_store_
  auto it = node_store_.find(frame_id);
  if (it == node_store_.end()) {
    return; // Frame not found, directly return
  }
  
  LRUKNode& node = it->second;
  
  // If frame is not evictable, throw exception
  if (!node.is_evictable_) {
    throw std::invalid_argument("Cannot remove non-evictable frame");
  }
  
  // Remove the frame and decrement size
  node_store_.erase(it);
  curr_size_--;
}

/**
 * TODO(P1): Add implementation
 *
 * @brief Return replacer's size, which tracks the number of evictable frames.
 *
 * @return size_t
 */
auto LRUKReplacer::Size() -> size_t { 
  std::lock_guard<std::mutex> lock(latch_);
  return curr_size_; 
}

}  // namespace bustub
