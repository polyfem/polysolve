#include <catch2/catch.hpp>
#include <polysolve/JSONUtils.hpp>

using polysolve::json;

TEST_CASE("reaudit-json-validates-shape-before-writing", "[reaudit][json]")
{
    Eigen::Vector3d v = Eigen::Vector3d::Constant(9);
    for (const json &bad : {json::array({1, 2, 3, 4}), json::array({1, 2}),
                           json::array(), json(1), json("invalid"), json::object(),
                           json::array({1, true, 3}), json::array({1, "x", 3}),
                           json::array({{1, 2}, {3, 4}})})
    {
        INFO(bad.dump());
        CHECK_THROWS(bad.get_to(v));
        CHECK(v == Eigen::Vector3d::Constant(9));
    }
    REQUIRE_NOTHROW(json::array({1, 2, 3}).get_to(v));
    CHECK(v == Eigen::Vector3d(1, 2, 3));
    REQUIRE_NOTHROW(json::array({{4}, {5}, {6}}).get_to(v));
    CHECK(v == Eigen::Vector3d(4, 5, 6));

    Eigen::RowVector3d row;
    REQUIRE_NOTHROW(json::array({1, 2, 3}).get_to(row));
    CHECK(row == Eigen::RowVector3d(1, 2, 3));
    Eigen::Matrix2d square = Eigen::Matrix2d::Constant(9);
    CHECK_THROWS(json::array({{1, 2, 3}, {4, 5, 6}}).get_to(square));
    CHECK_THROWS(json::array({1, 2, 3, 4}).get_to(square));
    CHECK(square == Eigen::Matrix2d::Constant(9));
    REQUIRE_NOTHROW(json::array({{1, 2}, {3, 4}}).get_to(square));
    CHECK(square(1, 0) == 3);

    using Bounded = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 2, 3>;
    Bounded bounded;
    CHECK_THROWS(json::array({{1}, {2}, {3}}).get_to(bounded));
    CHECK_THROWS(json::array({{1, 2, 3, 4}}).get_to(bounded));
    REQUIRE_NOTHROW(json::array({{1, 2, 3}, {4, 5, 6}}).get_to(bounded));
    CHECK(bounded.rows() == 2);
    CHECK(bounded.cols() == 3);
    Eigen::Matrix<double, 2, Eigen::Dynamic> partial;
    CHECK_THROWS(json::array({{1, 2}}).get_to(partial));
    REQUIRE_NOTHROW(json::array({{1}, {2}}).get_to(partial));

    Eigen::MatrixXd dynamic = Eigen::MatrixXd::Constant(2, 2, 9);
    for (const json &bad : {json(nullptr), json(false), json::array({{1, 2}, {3}}),
                           json::array({json::array({1}), 2}), json::array({{1, "x"}})})
    {
        CHECK_THROWS(bad.get_to(dynamic));
        CHECK(dynamic == Eigen::MatrixXd::Constant(2, 2, 9));
    }
    REQUIRE_NOTHROW(json(3).get_to(dynamic));
    CHECK(dynamic.rows() == 1);
    CHECK(dynamic.cols() == 1);
    CHECK(dynamic(0, 0) == 3);
    REQUIRE_NOTHROW(json::array().get_to(dynamic));
    CHECK(dynamic.size() == 0);
}

TEST_CASE("reaudit-json-validates-rank-and-coefficients-before-writing", "[reaudit][json]")
{
    const json malformed[] = {
        nullptr, false, true, "invalid", json::object(),
        json::array({true, 2}), json::array({1, false}), json::array({1, nullptr}),
        json::array({1, json::array({2})}),
        json::array({json::object({{"a", 1}}), json::object({{"b", 2}})}),
        json::array({json::array({1, 2}), json::object({{"a", 3}, {"b", 4}})}),
        json::array({json::array({1, 2}), nullptr}),
        json::array({{1, 2}, {3, false}}), json::array({{1, 2}, {3, "bad"}}),
        json::array({json::array({json::array({1})})}),
        json::array({json::array(), json::array({1})})};
    for (const auto &bad : malformed)
    {
        INFO(bad.dump());
        Eigen::MatrixXd matrix = Eigen::MatrixXd::Constant(2, 2, 9);
        CHECK_THROWS(bad.get_to(matrix));
        CHECK(matrix == Eigen::MatrixXd::Constant(2, 2, 9));
    }
    Eigen::Matrix2d fixed = Eigen::Matrix2d::Constant(9);
    CHECK_THROWS(json::array({{1, 2}, {3, true}}).get_to(fixed));
    CHECK(fixed == Eigen::Matrix2d::Constant(9));
}

TEST_CASE("reaudit-json-scalar-and-empty-shapes", "[reaudit][json]")
{
    Eigen::Matrix<double, 1, 1> scalar;
    REQUIRE_NOTHROW(json(7).get_to(scalar));
    CHECK(scalar(0, 0) == 7);
    Eigen::VectorXd column = Eigen::VectorXd::Constant(3, 9);
    REQUIRE_NOTHROW(json(2.5).get_to(column));
    CHECK(column.size() == 1);
    CHECK(column(0) == 2.5);
    Eigen::RowVectorXd row = Eigen::RowVectorXd::Constant(3, 9);
    REQUIRE_NOTHROW(json(3).get_to(row));
    CHECK(row.size() == 1);
    CHECK(row(0) == 3);

    Eigen::Matrix2d fixed = Eigen::Matrix2d::Constant(9);
    CHECK_THROWS(json(1).get_to(fixed));
    CHECK_THROWS(json::array().get_to(fixed));
    CHECK(fixed == Eigen::Matrix2d::Constant(9));
    Eigen::Matrix<double, 2, Eigen::Dynamic> partial = Eigen::MatrixXd::Constant(2, 3, 9);
    CHECK_THROWS(json(1).get_to(partial));
    CHECK(partial == Eigen::MatrixXd::Constant(2, 3, 9));
    REQUIRE_NOTHROW(json::array().get_to(partial));
    CHECK(partial.rows() == 2);
    CHECK(partial.cols() == 0);

    Eigen::Matrix<double, 0, 0> empty;
    CHECK_THROWS(json(1).get_to(empty));
    CHECK_THROWS(json::array({{1}}).get_to(empty));
    REQUIRE_NOTHROW(json::array().get_to(empty));
    Eigen::Matrix<double, 0, 2> zero_rows;
    CHECK_THROWS(json::array({{1, 2}}).get_to(zero_rows));
    REQUIRE_NOTHROW(json::array().get_to(zero_rows));
    Eigen::Matrix<double, 2, 0> zero_cols;
    REQUIRE_NOTHROW(json::array({json::array(), json::array()}).get_to(zero_cols));
    CHECK(zero_cols.rows() == 2);
    CHECK(zero_cols.cols() == 0);
}

TEST_CASE("reaudit-json-bounded-flat-and-zero-capacity", "[reaudit][json]")
{
    using BoundedColumn = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 3, 1>;
    using BoundedRow = Eigen::Matrix<double, 1, Eigen::Dynamic, Eigen::RowMajor, 1, 3>;
    BoundedColumn column = Eigen::Vector2d::Constant(9);
    BoundedRow row = Eigen::RowVector2d::Constant(9);
    CHECK_THROWS(json::array({1, 2, 3, 4}).get_to(column));
    CHECK(column == Eigen::Vector2d::Constant(9));
    CHECK_THROWS(json::array({1, 2, 3, 4}).get_to(row));
    CHECK(row == Eigen::RowVector2d::Constant(9));
    REQUIRE_NOTHROW(json::array({1, 2, 3}).get_to(column));
    REQUIRE_NOTHROW(json::array({1, 2, 3}).get_to(row));
    CHECK(column == Eigen::Vector3d(1, 2, 3));
    CHECK(row == Eigen::RowVector3d(1, 2, 3));

    using ZeroCapacity = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 2, 0>;
    ZeroCapacity zero;
    CHECK_THROWS(json(1).get_to(zero));
    CHECK_THROWS(json::array({1}).get_to(zero));
    CHECK(zero.size() == 0);
    REQUIRE_NOTHROW(json::array({json::array(), json::array()}).get_to(zero));
    CHECK(zero.rows() == 2);
    CHECK(zero.cols() == 0);
}
