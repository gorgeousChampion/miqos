#pragma once
#include "optimizer.hpp"
#include <filesystem>

namespace miqos::execution {
enum class ProfileState { partial, complete, stale, invalid, obsolete };
struct ProfileInfo {
    std::string id, configuration;
    ProfileState state = ProfileState::invalid;
    std::int64_t created{};
    std::vector<optimization::Sample> observations;
};
struct ProfileList {
    std::vector<ProfileInfo> entries;
    bool truncated{};
};
ProfileList list_profiles(std::filesystem::path root = {});
bool remove_profile(const std::filesystem::path& root, std::string_view id);
int profile_command(int argc, wchar_t** argv);
} // namespace miqos::execution
